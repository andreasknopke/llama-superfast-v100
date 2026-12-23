"""Long-context prompt kinds used by the Muse V100 benchmark (same units as the earlier ab_test_t0.py)."""

CODE_UNIT = '''
def process_batch_{i}(items, config):
    """Process a batch of items with the given configuration."""
    results = []
    errors = []
    for idx, item in enumerate(items):
        try:
            validated = validate_item(item, config.schema)
            transformed = transform(validated, config.transforms[idx % len(config.transforms)])
            if config.dedupe and transformed.key in {{r.key for r in results}}:
                continue
            results.append(transformed)
        except ValidationError as e:
            errors.append((idx, str(e)))
            if config.fail_fast:
                raise
    summary = {{
        "processed": len(results),
        "failed": len(errors),
        "duration_ms": config.timeout * 1000,
    }}
    return BatchResult(results=results, errors=errors, summary=summary)


class DataPipeline_{i}:
    def __init__(self, source, sinks, buffer_size=1024):
        self.source = source
        self.sinks = sinks
        self.buffer = collections.deque(maxlen=buffer_size)
        self.stats = {{"in": 0, "out": 0, "dropped": 0}}

    def run(self, until=None):
        while True:
            batch = self.source.read(64)
            if not batch:
                break
            self.stats["in"] += len(batch)
            for record in batch:
                if self.filter(record):
                    self.buffer.append(record)
                else:
                    self.stats["dropped"] += 1
            for sink in self.sinks:
                n = sink.flush(self.buffer)
                self.stats["out"] += n
            if until and self.stats["out"] >= until:
                break
        return self.stats

    def filter(self, record):
        return record.ts > 0 and record.kind != "heartbeat"
'''

PROSE_UNIT = '''
The history of the region is shaped by its geography. Rivers provided the first
highways, and settlements clustered where waterways met or where a ford offered a
dry crossing. Merchants carried salt, iron, and cloth between the highland villages
and the coastal markets, and with the goods came languages, religions, and recipes.
Chronicles from the period describe festivals held at the solstices, when the guilds
marched through the lower town carrying banners stitched with their emblems.
Tax records, fragmentary as they are, suggest that harvests failed roughly once
every seven years, prompting the council to release grain from the communal stores.
Scholars debate whether the collapse of the old order was caused by climate, by
invasion, or by the slow erosion of legitimacy as the dynasty fractured into rival
branches. What is clear is that the transition took generations, not decades, and
that ordinary people experienced it as a gradual renegotiation of obligations
rather than a single dramatic rupture.
'''

THINK_UNIT = '''
Let me work through this step by step. First, I need to consider what the problem
is actually asking. The surface reading suggests a straightforward calculation, but
there are subtleties. Let me check the boundary conditions: if the input is empty,
the answer should be zero by convention, but if it contains a single element, the
comparison becomes degenerate. Now let me consider the alternative interpretation.
Under that reading, the constraint would be violated in the third case, so I should
reject it. But wait, maybe I'm being too hasty. Let me reconsider the second case
with a concrete example. Taking n=5, the recurrence gives 5, 9, 14, which matches
the pattern I observed earlier. However, the closed form predicts a different value
at n=6, so either my recurrence is wrong or the closed form applies only asymptotically.
Let me verify by induction. The base case holds. Assume it holds for k. Then for k+1,
the left side becomes... yes, that works out. So the recurrence is correct and the
closed form was misremembered. Moving on to the optimization: the naive approach is
O(n^2), but we can do better with memoization. The tradeoff is memory, which grows
linearly with the depth. For the expected input sizes this is fine. I should also
handle the edge case where the recursion depth exceeds the limit; an iterative
version avoids that entirely. Let me double-check the final answer against the
examples given. First example: matches. Second: matches. Third: off by one, which
suggests an inclusive/exclusive boundary issue. Fixing that, all three match.
'''


def build_prompt(kind, target_tokens):
    unit = {"code": CODE_UNIT, "prose": PROSE_UNIT, "thinking": THINK_UNIT}[kind]
    # ~4 chars per token heuristic
    reps = max(1, target_tokens * 4 // len(unit))
    body = "\n".join(unit.format(i=i) if kind == "code" else unit for i in range(reps))
    instr = {
        "code": "Review all the functions above and write a detailed analysis of every bug, edge case, and improvement opportunity you can find. Be exhaustive.",
        "prose": "Continue this chronicle in the same style for as long as you can, covering at least three more generations.",
        "thinking": "Now reason carefully about whether the conclusion above is correct, exploring every alternative, and give a final verdict with full justification.",
    }[kind]
    return body + "\n\n" + instr


