# A certificate for stopping at four

Write D(A) = minₓ maxᵢ |(Ax)ᵢ| for a 10 × 10 sign matrix and sign vector x. Use **unscaled** D for the threshold. The experiments report D/√10. We identified this certificate after collecting the measurements. It explains the exact agreement of the primary scores.

## From covering codes

Encode signs by bits. For a row r, the inner product with x is 10 − 2d(r,x), where d is Hamming distance. If D ≥ 6, then every x is within distance two of a row or its negative. Those 20 centers would form a binary radius-two covering code. [Kéri's tables, pp. 1 and 4](https://old.sztaki.hu/~keri/codes/2_tables.pdf) give K(10,2) ≥ 24, crediting [Habsieger and Plagne (2000)](https://doi.org/10.1016/S0012-365X(00)00011-X). Row sums are even, so D ≤ 4. We claim no new covering bound or record.

The ceiling is attainable. Take the eight rows with every sign pattern on the first three coordinates and positive signs on the last seven. Append any two rows. For any x the last seven entries sum to an odd integer. Choose the first three signs so their products with x all have that sum's sign. The absolute row sum is at least four.

An incumbent of discrepancy four cannot improve on the primary objective. A rule that otherwise executes exactly the original search until the first such incumbent preserves its final primary score on every random tape. The count of minimizing vectors can still decrease.

## Independent finite check

Run `python check.py` here. This standard-library check uses only the special antipodal structure. A row and its complement cover 112 words. Partition the rows by parity of Hamming weight, which complementing preserves. For two rows of the same parity, XOR both with the first row, complement the second if necessary and permute coordinates. The only possible second weights are 0, 2 and 4. The largest two-row union is 212, so any row after the first contributes at most 100 new words within its group. For each canonical pair, enumeration of all 512 even third rows bounds every three-row union by 302. Summing these bounds for the two parity groups over every possible split of ten rows covers at most 1,014 of 1,024 words. This rules out discrepancy six independently of the cited table. A second check evaluates the explicit witness on the entire cube.
