import os, csv, random, argparse, warnings
import numpy as np
import torch
from tqdm import tqdm
from retinaface.pre_trained_models import get_model
from model import Detector
from preprocess import extract_frames
from datasets import *
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')

INIT = {'FFIW':'init_ffiw','FF':'init_ff','DFD':'init_dfd',
        'DFDC':'init_dfdc','DFDCP':'init_dfdcp','CDF':'init_cdf'}

def main(args):
    model = Detector().to(device)
    model.load_state_dict(torch.load(args.weight_name)["model"])
    model.eval()

    face_detector = get_model("resnet50_2020-07-20", max_size=2048, device=device)
    face_detector.eval()

    if args.dataset not in INIT:
        raise NotImplementedError(args.dataset)
    video_list, target_list = globals()[INIT[args.dataset]]()

    if args.limit:
        pos = [i for i,t in enumerate(target_list) if t==1]
        neg = [i for i,t in enumerate(target_list) if t==0]
        rng, k = random.Random(1), args.limit//2
        keep = sorted(rng.sample(pos, min(k,len(pos))) + rng.sample(neg, min(k,len(neg))))
        video_list  = [video_list[i]  for i in keep]
        target_list = [target_list[i] for i in keep]
        print(f'limited to {len(video_list)} videos ({sum(target_list)} fake)')

    fout = open(args.output, 'w', newline='')
    wr = csv.writer(fout)
    wr.writerow(['video','label','score','n_frames','n_faces','status','error'])

    output_list, n_fail = [], 0
    for filename, label in tqdm(list(zip(video_list, target_list))):
        n_frames_used = n_faces = 0
        status, err = 'ok', ''
        try:
            face_list, idx_list = extract_frames(filename, args.n_frames, face_detector)
            with torch.no_grad():
                img = torch.tensor(face_list).to(device).float()/255
                pred = model(img).softmax(1)[:,1]
            pred_list, idx_img = [], -1
            for i in range(len(pred)):
                if idx_list[i] != idx_img:
                    pred_list.append([]); idx_img = idx_list[i]
                pred_list[-1].append(pred[i].item())
            pred_res = np.array([max(p) for p in pred_list])
            pred = float(pred_res.mean())
            n_frames_used, n_faces = len(pred_res), len(idx_list)
        except Exception as e:
            pred, status, err = 0.5, 'fail', f'{type(e).__name__}: {e}'
            n_fail += 1
        output_list.append(pred)
        wr.writerow([filename, label, f'{pred:.6f}', n_frames_used, n_faces, status, err])
        fout.flush()
    fout.close()

    auc = roc_auc_score(target_list, output_list)
    print(f'{args.dataset}| AUC: {auc:.4f}')
    print(f'videos: {len(output_list)}   failed (scored 0.5): {n_fail}')
    print(f'wrote {args.output}')

if __name__=='__main__':
    seed=1
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda')

    parser=argparse.ArgumentParser()
    parser.add_argument('-w',dest='weight_name',type=str)
    parser.add_argument('-d',dest='dataset',type=str)
    parser.add_argument('-n',dest='n_frames',default=32,type=int)
    parser.add_argument('-o',dest='output',type=str,default='scores.csv')
    parser.add_argument('--limit',dest='limit',type=int,default=0)
    args=parser.parse_args()
    main(args)
