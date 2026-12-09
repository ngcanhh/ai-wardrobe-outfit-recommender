"""Filter → generate → score → history penalty → diversity selection."""
from datetime import date, timedelta

from wardrobe.generation import explain_missing, filter_items, generate_candidates
from wardrobe.models import Item, Recommendation, Request, Result, Wear
from wardrobe.scoring import BaselineScorer, Scorer

MAX_CANDIDATES = 50_000


def recommend(items: list[Item], request: Request, history: list[Wear] | None = None,
              scorer: Scorer | None = None, today: date | None = None) -> Result:
    scorer = scorer or BaselineScorer()
    today = today or date.today()
    result = Result()
    available, errors = filter_items(items, request)
    if errors:
        result.messages.extend(errors)
        return result
    recent = [wear for wear in history or [] if today - timedelta(days=request.recent_days - 1) <= wear.worn_on <= today]
    signatures = {tuple(sorted(wear.item_ids)) for wear in recent}
    recent_ids = {item_id for wear in recent for item_id in wear.item_ids}
    pool = []
    seen = set()
    skipped = 0
    for index, outfit in enumerate(generate_candidates(available, request)):
        if index >= MAX_CANDIDATES:
            result.messages.append(f"Tủ có nhiều tổ hợp; chỉ xét {MAX_CANDIDATES:,} tổ hợp đầu theo ID. Hãy thêm điều kiện để thu hẹp; đây chưa phải tìm kiếm toàn bộ.")
            break
        result.candidate_count += 1
        signature = tuple(sorted(item.id for item in outfit))
        if signature in seen:
            continue
        seen.add(signature)
        if request.avoid_recent and signature in signatures:
            skipped += 1
            continue
        score = scorer.score(outfit, request)
        components = dict(score.components)
        reasons = list(score.reasons)
        penalty = (20 if signature in signatures else 0) + 10 * mean_recent(outfit, recent_ids)
        components["Lặp gần đây"] = -penalty
        if penalty:
            reasons.append(f"Giảm {penalty:.1f} điểm vì dùng món/outfit đã mặc trong {request.recent_days} ngày gần đây.")
        if request.required_id:
            reasons.append(f"Đã giữ món bắt buộc {request.required_id}.")
        pool.append(Recommendation(outfit, score.total - penalty, components, tuple(reasons), scorer.name))
    if not pool:
        result.messages.append("Mọi outfit hợp lệ đều đã mặc trong khoảng lịch sử đã chọn. Có thể tắt ‘Không lặp outfit gần đây’ hoặc rút ngắn khoảng ngày." if skipped else explain_missing(available, request))
        return result
    # Greedy MMR-style reranking. Compare the base outfit, ignoring jackets, so
    # adding/removing a jacket alone never consumes another recommendation slot.
    while pool and len(result.outfits) < request.limit:
        selected_cores = [core(outfit) for outfit in result.outfits]
        pool = [outfit for outfit in pool if core(outfit) not in selected_cores]
        if not pool:
            break
        def overlap(outfit: Recommendation) -> float:
            ids = core(outfit)
            return max((len(ids & other) / len(ids | other) for other in selected_cores), default=0)
        best = min(pool, key=lambda outfit: (-(outfit.score - 15 * overlap(outfit)), outfit.signature))
        diversity_penalty = 15 * overlap(best)
        reasons = best.reasons + ((f"Giảm {diversity_penalty:.1f} điểm ưu tiên để đa dạng so với các gợi ý đã chọn.",) if diversity_penalty else ())
        result.outfits.append(Recommendation(best.items, round(best.score - diversity_penalty, 2),
                                            {**best.components, "Đa dạng": -diversity_penalty}, reasons, best.engine))
        pool.remove(best)
    if len(result.outfits) < request.limit:
        result.messages.append(f"Có {len(result.outfits)} outfit khác nhau về bộ đồ chính đáp ứng yêu cầu; không thêm gợi ý trùng chỉ để đủ {request.limit}.")
    return result


def mean_recent(items: tuple[Item, ...], recent_ids: set[str]) -> float:
    return sum(item.id in recent_ids for item in items) / len(items)


def core(outfit: Recommendation) -> frozenset[str]:
    return frozenset(item.id for item in outfit.items if item.category != "jacket")
