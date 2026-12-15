# Stronger feedback test

After the first 8,192 cap-set trials we selected prices 0.01 and 0.03 and froze the stronger test in design.md. On 32,768 additional starts, all six clocks were scored and checked. The eight observed initial sizes admit 1,679,616 different assignments to the six clocks. Maximizing the sum separately for each size yields a retrospective mean of 37.309357. The paid controller sees only whether size has reached 37. Both paid policies use the same 4,096 development starts as before.

| Price | Gross vertices | Reads per start | Net vertices | Gain over exact initial size (lower) | Gain over repeated threshold (lower) |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 37.350769 | 1.049713 | 37.340272 | +0.030915 (+0.016127) | −0.003668 (−0.006730) |
| 0.03 | 37.344757 | 0.838501 | 37.319602 | +0.010245 (−0.004276) | +0.007142 (+0.003469) |

The repeated threshold acquired 1.574005 readings per start. The first paid policy read 33.3% less often, the second 46.7% less often. All workers made 20 proposals after initialization. The approximate lower limits use the one-sided 95% procedure in design.md. The few rare initial sizes constrain precision. At the lower price there is evidence of an advantage over initial cardinality. At the higher price there is evidence of an advantage over repeated checking. Neither price establishes both advantages simultaneously.
