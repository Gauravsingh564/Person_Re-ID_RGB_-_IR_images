# ===== P2: Data - locate SYSU-MM01, standard split, uint8 cache, identity-balanced RGB/IR loader =====
def find_sysu_roots(base='/kaggle/input', max_depth=6):
    """Walk /kaggle/input but never descend into cam*/ image folders (fast)."""
    roots = []
    for dirpath, dirnames, _ in os.walk(base):
        if 'exp' in dirnames and os.path.exists(os.path.join(dirpath, 'exp', 'train_id.txt')):
            roots.append(dirpath)
        depth = dirpath[len(base):].count(os.sep)
        dirnames[:] = [] if depth >= max_depth else [d for d in dirnames if not d.startswith('cam')]
    return roots

roots = find_sysu_roots()
print('Candidate roots:', roots)
assert roots, 'Could not find exp/train_id.txt under /kaggle/input - check the dataset layout'
DATA_ROOT = roots[0]
print('DATA_ROOT =', DATA_ROOT)
print('Contents:', sorted(os.listdir(DATA_ROOT)))
for c in range(1, 7):
    d = os.path.join(DATA_ROOT, f'cam{c}')
    if os.path.isdir(d):
        print(f'  cam{c}: {len(os.listdir(d))} identity folders')

from concurrent.futures import ThreadPoolExecutor
RGB_CAMS, IR_CAMS = [1, 2, 4, 5], [3, 6]

def read_ids(name):
    with open(os.path.join(DATA_ROOT, 'exp', name)) as f:
        return [int(x) for x in f.read().strip().split(',') if x.strip()]

train_ids = sorted(set(read_ids('train_id.txt') + read_ids('val_id.txt')))   # 395 IDs
test_ids = sorted(read_ids('test_id.txt'))                                    # 96 IDs
print(f'train IDs: {len(train_ids)} | test IDs: {len(test_ids)}')

def collect(ids, cams):
    paths, pids, camids = [], [], []
    for pid in ids:
        for c in cams:
            d = os.path.join(DATA_ROOT, f'cam{c}', f'{pid:04d}')
            if os.path.isdir(d):
                for fn in sorted(os.listdir(d)):
                    if fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                        paths.append(os.path.join(d, fn)); pids.append(pid); camids.append(c)
    return paths, np.array(pids), np.array(camids)

def load_resized(paths, tag):
    cache = os.path.join(CFG['work_dir'], f'cache_{tag}_{CFG["img_h"]}x{CFG["img_w"]}.npy')
    if os.path.exists(cache):
        arr = np.load(cache, mmap_mode='r')   # memory-mapped: read from disk, not held in RAM
        if len(arr) == len(paths):
            print(f'  {tag}: loaded cache {arr.shape}')
            return arr
    def _load(p):
        return np.asarray(Image.open(p).convert('RGB').resize((CFG['img_w'], CFG['img_h']), Image.BILINEAR))
    t0 = time.time()
    with ThreadPoolExecutor(16) as ex:
        arr = np.stack(list(ex.map(_load, paths)))
    np.save(cache, arr)
    print(f'  {tag}: {arr.shape} decoded in {time.time() - t0:.0f}s')
    del arr
    return np.load(cache, mmap_mode='r')   # re-open memory-mapped so the decoded copy is not held in RAM

tr_rgb_paths, tr_rgb_pids, tr_rgb_cams = collect(train_ids, RGB_CAMS)
tr_ir_paths, tr_ir_pids, tr_ir_cams = collect(train_ids, IR_CAMS)
te_rgb_paths, te_rgb_pids, te_rgb_cams = collect(test_ids, RGB_CAMS)
te_ir_paths, te_ir_pids, te_ir_cams = collect(test_ids, IR_CAMS)
print(f'train RGB {len(tr_rgb_paths)} | train IR {len(tr_ir_paths)} | test RGB {len(te_rgb_paths)} | test IR {len(te_ir_paths)}')

pid2label = {p: i for i, p in enumerate(train_ids)}
tr_rgb_labels = np.array([pid2label[p] for p in tr_rgb_pids])
tr_ir_labels = np.array([pid2label[p] for p in tr_ir_pids])
NUM_CLASSES = len(train_ids)

tr_rgb_imgs = load_resized(tr_rgb_paths, 'train_rgb')
tr_ir_imgs = load_resized(tr_ir_paths, 'train_ir')
te_rgb_imgs = load_resized(te_rgb_paths, 'test_rgb')
te_ir_imgs = load_resized(te_ir_paths, 'test_ir')

import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader

MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)   # CLIP normalisation
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

class ChannelAug:
    """CAJ-style colour robustness: sometimes replace RGB by one random channel or by grayscale."""
    def __call__(self, x):  # x: (3,H,W) in [0,1]
        r = random.random()
        if r < 0.25:
            c = random.randint(0, 2); x = x[c:c + 1].repeat(3, 1, 1)
        elif r < 0.5:
            g = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]; x = g.unsqueeze(0).repeat(3, 1, 1)
        return x

_base = [T.ToPILImage(), T.Pad(10), T.RandomCrop((CFG['img_h'], CFG['img_w'])), T.RandomHorizontalFlip(), T.ToTensor()]
tf_rgb = T.Compose(_base + [ChannelAug()])
tf_ir = T.Compose(_base)

from torch.utils.data import Sampler

class SYSUTrain(Dataset):
    """Indexed by (rgb_index, ir_index) pairs that the sampler produces."""
    def __init__(self, rgb, rgb_lab, ir, ir_lab):
        self.rgb, self.rgb_lab, self.ir, self.ir_lab = rgb, rgb_lab, ir, ir_lab
    def __len__(self):
        return len(self.rgb)
    def __getitem__(self, pair):
        r, s = pair
        return tf_rgb(np.asarray(self.rgb[r])), tf_ir(np.asarray(self.ir[s])), self.rgb_lab[r], self.ir_lab[s]

_rgb_pos = {l: np.where(tr_rgb_labels == l)[0] for l in np.unique(tr_rgb_labels)}
_ir_pos = {l: np.where(tr_ir_labels == l)[0] for l in np.unique(tr_ir_labels)}
_ids = np.array(sorted(set(_rgb_pos) & set(_ir_pos)))

def make_epoch_indices(P, K, iters):
    """Each batch: P identities, K RGB + K IR images each; RGB and IR lists are position-aligned by identity."""
    idx_rgb, idx_ir = [], []
    for _ in range(iters):
        for l in np.random.choice(_ids, P, replace=False):
            idx_rgb.extend(np.random.choice(_rgb_pos[l], K, replace=len(_rgb_pos[l]) < K))
            idx_ir.extend(np.random.choice(_ir_pos[l], K, replace=len(_ir_pos[l]) < K))
    return np.array(idx_rgb), np.array(idx_ir)

class PairPKSampler(Sampler):
    """Draws a fresh identity-balanced (rgb, ir) pair list every time an epoch starts (runs in the main process)."""
    def __init__(self, P, K, iters):
        self.P, self.K, self.iters = P, K, iters
    def __len__(self):
        return self.iters * self.P * self.K
    def __iter__(self):
        idx_rgb, idx_ir = make_epoch_indices(self.P, self.K, self.iters)
        return iter(zip(idx_rgb.tolist(), idx_ir.tolist()))

train_set = SYSUTrain(tr_rgb_imgs, tr_rgb_labels, tr_ir_imgs, tr_ir_labels)
_loaders = {}

def make_train_loader(iters, persistent=None):
    """Long runs reuse ONE loader whose workers stay alive across epochs (a new loader + 4 new
    worker processes every epoch leaked ~0.5 GB host RAM per epoch). Short runs get a throwaway loader."""
    persistent = iters >= 100 if persistent is None else persistent
    if persistent and iters in _loaders:
        return _loaders[iters]
    dl = DataLoader(train_set, batch_size=CFG['P'] * CFG['K'], sampler=PairPKSampler(CFG['P'], CFG['K'], iters),
                    num_workers=CFG['num_workers'], pin_memory=False, drop_last=True,   # no pin thread (host-RAM growth)
                    persistent_workers=persistent and CFG['num_workers'] > 0)
    if persistent:
        _loaders[iters] = dl
    return dl

xr, xi, yr, yi = next(iter(make_train_loader(2)))
print('batch RGB', tuple(xr.shape), '| batch IR', tuple(xi.shape), '| labels aligned:', bool((yr == yi).all()))
