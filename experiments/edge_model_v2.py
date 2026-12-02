# -*- coding: utf-8 -*-
"""Asymmetric edge predictor trained on the expanded 12-font corpus."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.cooltype_compat_lab import (
    GLYPH_GRID_TEXT, PHASE_COUNT, SPARSE_GLYPH_GRID_TEXT, SPARSE_PHASES,
    _boundary_agreement, render_local_glyph_phase_grid, render_local_sparse_glyph_phase_grid,
)
from experiments.geometry_conditioned_cooltype import (
    TILE_W, TILE_H, THRESHOLDS, _adjust_edges, edge_label, extract_features,
    extract_outline_features,
)
from utils.font_registry import get_font_path


def dataset(reference_path, font_name, sparse=False, training=True):
    font_path=get_font_path(font_name);ref=np.asarray(Image.open(reference_path).convert('RGBA'))[:,:,3]
    glyphs=SPARSE_GLYPH_GRID_TEXT if sparse else GLYPH_GRID_TEXT;phases=SPARSE_PHASES if sparse else range(PHASE_COUNT)
    local=render_local_sparse_glyph_phase_grid(font_path) if sparse else render_local_glyph_phase_grid(font_path,30,72)
    features=[];labels=[];tiles=[]
    for row,phase in enumerate(phases):
        for gi,glyph in enumerate(glyphs):
            x1,x2=gi*TILE_W,(gi+1)*TILE_W;y1,y2=row*TILE_H,(row+1)*TILE_H
            src,target=local[y1:y2,x1:x2],ref[y1:y2,x1:x2]
            f=extract_features(src,phase)+list(extract_outline_features(font_path,glyph,phase));features.append(f)
            left,top,right,bottom,threshold=edge_label(target,src);labels.append([left+1,top+1,right+1,bottom+1,THRESHOLDS.index(threshold)])
            tiles.append((src,target,f))
    return np.asarray(features),np.asarray(labels),tiles


def evaluate(models,tiles):
    matches=tests=inter=union=0
    for src,target,features in tiles:
        predicted=[int(model.predict(np.asarray([features]))[0]) for model in models]
        left,top,right,bottom=[value-1 for value in predicted[:4]];threshold=THRESHOLDS[predicted[4]]
        candidate=_adjust_edges(src,left,top,right,bottom)>=threshold;reference=target>0
        m,t=_boundary_agreement(reference,candidate);matches+=m;tests+=t
        inter+=int(np.count_nonzero(reference&candidate));union+=int(np.count_nonzero(reference|candidate))
    return {'collision_decision_agreement':matches/tests,'binary_iou':inter/union}


def main():
    root=Path('tmp/cooltype_glyph_grid');sr=Path('tmp/cooltype_sparse')
    full=[('photoshop_smooth.png','2v_CCWildWordsRoman'),('photoshop_arial_smooth.png','ArialMT'),('photoshop_comic_smooth.png','ComicSansMS'),('photoshop_impact_smooth.png','Impact'),('photoshop_times_smooth.png','TimesNewRomanPSMT'),('photoshop_verdana_smooth.png','Verdana'),('photoshop_trebuchet_smooth.png','TrebuchetMS'),('photoshop_calibri_smooth.png','Calibri')]
    sparse=[('photoshop_cambria.png','Cambria'),('photoshop_tahoma.png','Tahoma'),('photoshop_segoe.png','SegoeUI'),('photoshop_courier.png','CourierNewPSMT')]
    sets=[dataset(root/f,n) for f,n in full]+[dataset(sr/f,n,True) for f,n in sparse]
    x=np.concatenate([s[0] for s in sets]);y=np.concatenate([s[1] for s in sets])
    models=[]
    for column in range(5):
        model=HistGradientBoostingClassifier(max_iter=180,learning_rate=.08,max_leaf_nodes=7,min_samples_leaf=12,l2_regularization=.5,class_weight='balanced',random_state=100+column).fit(x,y[:,column]);models.append(model)
    _,_,held=dataset(root/'photoshop_georgia_smooth.png','Georgia')
    report={'train_fonts':[n for _,n in full+sparse],'train_glyph_tiles':int(len(x)),'held_out_font':'Georgia',**evaluate(models,held)}
    out=Path('tmp/edge_model_v2');out.mkdir(parents=True,exist_ok=True);(out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
