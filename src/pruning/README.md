stub file for the pruning directory. Notice how it is outside the 'model' folder since pruning can be applied to the model directly before HE stuff, or even with HE stuff. both should be accounted for.

## Files
- `pruners.py`: `ChanStructPruner` (L1 filter pruning, compacted) and `PrunePermutePackPruner` (HE-PEx: magnitude prune, channel permutation by balanced k-means, tile/row removal, expand; masked, same shapes).
- `he_cost.py`: client input ciphertexts, ct x pt multiplications and result ciphertexts per conv for the im2col packing in `src/HEMatMul` (matches `HEMMClient.plan` for dense layers). Zero rows of W' need no client ciphertext; zero tiles (one row x one group of `copies` filters) need no multiplication.
- `checkpoint.py`: save and load pruned models.
