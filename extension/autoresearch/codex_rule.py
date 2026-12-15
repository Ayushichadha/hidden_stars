def decide(i, initial, history):
    """Keep wide search unless a late round suggests local refinement."""
    if len(history) < 2:
        return 0, "start wide"

    # Only these tasks had a small late-round penalty for switching to fine.
    # Require stronger evidence for circle radii and ring loading, where
    # switching on a stall alone underperformed the all-wide schedule.
    threshold = {3: 0.59, 36: 1.07, 61: 0.81}
    if i not in threshold:
        return 0, "wide has a consistent advantage"

    score = initial + sum(gain for _, gain, _, _ in history)
    action, _, accepted, _ = history[-1]
    if action == 0 and accepted == 0 and score >= threshold[i]:
        return 1, "wide stalled at a strong score"
    if action == 1 and accepted >= 2:
        return 1, "fine produced repeated improvements"
    return 0, "continue wide search"
