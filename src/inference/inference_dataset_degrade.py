import os, csv, random, argparse, warnings, sys
import numpy as np, torch, pandas as pd
from tqdm import tqdm
from retinaface.pre_trained_models import get_model
from model import Detector
from preprocess import extract_frames
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')

sys.path.insert(0, '/kaggle/working/BSRGAN_implementation')
from degrade_notf import degradation_pipeline_notf

def to_hwc(x):
    x = np.asarray(x)
    return np.transpose(x, (1, 2, 0)) if x.ndim == 3 and x.shape[0] == 3 else x

def to_chw(x, was_chw):
    return np.transpose(x, (2, 0, 1)) if was_chw else x

def main(args):
    model = Detector().to(device)
    model.load_state_dict(torch.load(args.weight_name)["model"]); model.eval()
    face_detector = get_model("resnet50_2020-07-20", max_size=2048, device=device)
    face_detector.eval()

    sub = pd.read_csv(args.subset_file)
    video_list, target_list = sub['video'].tolist(), sub['label'].tolist()
    print(f"{len(video_list)} videos | degrade={'YES' if args.degrade else 'NO'}\n")

    fout = open(args.output, 'w', newline=''); wr = csv.writer(fout)
    wr.writerow(['video','label','score','n_frames','n_faces','status','error'])

    output_list, n_fail, n_deg_fail = [], 0, 0
    for idx, (filename, label) in enumerate(tqdm(list(zip(video_list, target_list)))):
        nf = nfa = 0; status, err = 'ok', ''
        try:
            face_list, idx_list = extract_frames(filename, args.n_frames, face_detector)
            nfa = len(idx_list)

            if args.degrade:
                random.seed(args.degrade_seed + idx)
                np.random.seed(args.degrade_seed + idx)
                out = []
                for fimg in face_list:
                    arr = np.asarray(fimg)
                    was_chw = (arr.ndim == 3 and arr.shape[0] == 3)
                    try:
                        hwc = to_hwc(arr)
                        d = degradation_pipeline_notf(
                                np.clip(hwc, 0, 255).astype(np.uint8).astype(np.float32))
                        d = np.clip(d, 0, 255).astype(np.uint8)
                        out.append(to_chw(d, was_chw))
                    except Exception:
                        n_deg_fail += 1
                        out.append(np.clip(arr, 0, 255).astype(np.uint8))
                face_list = out

            with torch.no_grad():
                img = torch.tensor(np.array(face_list)).to(device).float()/255
                pred = model(img).softmax(1)[:,1]

            pred_list, idx_img = [], -1
            for i in range(len(pred)):
                if idx_list[i] != idx_img:
                    pred_list.append([]); idx_img = idx_list[i]
                pred_list[-1].append(pred[i].item())

            pred_res = np.array([max(p) for p in pred_list])
            pred = float(pred_res.mean()); nf = len(pred_res)

        except Exception as e:
            pred, status, err = 0.5, 'fail', f'{type(e).__name__}: {e}'; n_fail += 1

        output_list.append(pred)
        wr.writerow([filename, label, f'{pred:.6f}', nf, nfa, status, err]); fout.flush()

    fout.close()
    print(f'\nAUC: {roc_auc_score(target_list, output_list):.4f}')
    print(f'videos: {len(output_list)}  failed: {n_fail}  degrade-op failures: {n_deg_fail}')
    print(f'wrote {args.output}')

if __name__=='__main__':
    random.seed(1); np.random.seed(1); torch.manual_seed(1); torch.cuda.manual_seed(1)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    device = torch.device('cuda')
    ap = argparse.ArgumentParser()
    ap.add_argument('-w', dest='weight_name', required=True)
    ap.add_argument('-n', dest='n_frames', default=32, type=int)
    ap.add_argument('-subset', dest='subset_file', default='results/subset_200.csv')
    ap.add_argument('--degrade', dest='degrade', action='store_true')
    ap.add_argument('--seed', dest='degrade_seed', type=int, default=42)
    ap.add_argument('-o', dest='output', default='scores.csv')
    main(ap.parse_args())
