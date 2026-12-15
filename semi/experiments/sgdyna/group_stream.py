# Research Task SGDyna, Experiment D: the batch stream of a gradient group.
#
# The reference loop draws, per optimizer step, one batch of 4 unlabelled and
# 4 labelled crops through TwoStreamBatchSampler (primary = unlabelled cases,
# secondary = labelled cases, numpy-shuffled). D0-D3 need K unlabelled batches
# per step with every sub-batch built EXACTLY as an unlabelled batch of the
# reference (4 independently augmented crops of 4 cases, one dataset item per
# case): GroupBatchSampler concatenates K CONSECUTIVE reference batches, so
# mix_collate_fn receives K x (4 U + 4 L) samples and returns 16 U and 16 L
# crops in stream order. One epoch keeps `len(inner)` optimizer steps, i.e.
# K passes over the unlabelled pool instead of one; the LR / progress time
# scale (len(trainloader) x epochs) is unchanged.
#
#   primary   : u_1 u_2 u_3 u_4 | ... (K x 4 unlabelled crops)
#   secondary : l_1 l_2 l_3 l_4 | ... (K x 4 labelled crops)
#
# RNG use is the reference's (numpy permutations of the inner sampler), so all
# arms started from the same fork state see the same stream.
class GroupBatchSampler:
    """K consecutive batches of a reference two-stream sampler per step."""

    def __init__(self, inner, group):
        if int(group) < 1:
            raise ValueError('group size must be >= 1')
        self._inner = inner
        self.group = int(group)

    def __len__(self):
        return len(self._inner)

    def __iter__(self):
        n = len(self._inner)
        it = iter(self._inner)
        for _ in range(n):
            idx = []
            for _ in range(self.group):
                try:
                    idx += list(next(it))
                except StopIteration:          # the inner stream ended: next pass
                    it = iter(self._inner)
                    idx += list(next(it))
            yield idx

    # the recorder API of the wrapped sampler (records / save), when present
    def __getattr__(self, name):
        return getattr(self._inner, name)


def split_grouped(labeled_data, unlabeled_data, group, anchor, device='cuda'):
    """The anchor's labelled and unlabelled sub-batches of a grouped step (on
    `device`), and the K unlabelled sub-batches. Sub-batch k of the labelled
    stream is the one the reference sampler paired with unlabelled sub-batch k."""
    k = int(group)
    img_x, mask_x = labeled_data[0], labeled_data[1]
    n = img_x.shape[0]
    if n % k:
        raise ValueError(f'a grouped step needs a multiple of {k} labelled crops, got {n}')
    bs = n // k
    u_dev = [t.to(device, non_blocking=True) for t in unlabeled_data]
    unl = [dict(img_w=u_dev[0][j * bs:(j + 1) * bs], img_s=u_dev[1][j * bs:(j + 1) * bs],
                ignore=u_dev[2][j * bs:(j + 1) * bs]) for j in range(k)]
    a = int(anchor)
    lab = (img_x[a * bs:(a + 1) * bs].to(device, non_blocking=True),
           mask_x[a * bs:(a + 1) * bs].to(device, non_blocking=True))
    return lab, tuple(t[a * bs:(a + 1) * bs] for t in u_dev), unl
