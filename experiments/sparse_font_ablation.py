# -*- coding: utf-8 -*-
"""Greedy sparse-font ablation against the fixed Georgia holdout."""
from pathlib import Path
import json
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from experiments.pixel_edge_cooltype import load_font_samples, load_sparse_font_samples, evaluate
from utils.font_registry import get_font_path

def main():
    root=Path('tmp/cooltype_glyph_grid');sroot=Path('tmp/cooltype_sparse')
    full=[('photoshop_smooth.png','2v_CCWildWordsRoman'),('photoshop_arial_smooth.png','ArialMT'),('photoshop_comic_smooth.png','ComicSansMS'),('photoshop_impact_smooth.png','Impact'),('photoshop_times_smooth.png','TimesNewRomanPSMT'),('photoshop_verdana_smooth.png','Verdana'),('photoshop_trebuchet_smooth.png','TrebuchetMS'),('photoshop_calibri_smooth.png','Calibri')]
    base_sparse=[('photoshop_cambria.png','Cambria'),('photoshop_tahoma.png','Tahoma'),('photoshop_segoe.png','SegoeUI'),('photoshop_courier.png','CourierNewPSMT')]
    candidates=[('photoshop_consolas.png','Consolas'),('photoshop_arialn.png','ArialNarrow'),('photoshop_garamond.png','Garamond'),('photoshop_gothic.png','CenturyGothic')]
    base=[load_font_samples(root/f,get_font_path(n),True) for f,n in full]+[load_sparse_font_samples(sroot/f,get_font_path(n),True) for f,n in base_sparse]
    candidate_data={n:load_sparse_font_samples(sroot/f,get_font_path(n),True) for f,n in candidates}
    held=load_font_samples(root/'photoshop_georgia_smooth.png',get_font_path('Georgia'),False)
    results={}
    for name,extra in [('baseline',None),*[(n,d) for n,d in candidate_data.items()]]:
        sets=base+([] if extra is None else [extra]);x=np.concatenate([s[0] for s in sets]);y=np.concatenate([s[1] for s in sets])
        model=HistGradientBoostingClassifier(max_iter=220,learning_rate=.08,max_leaf_nodes=31,l2_regularization=.3,class_weight='balanced',random_state=42).fit(x,y)
        results[name]={'train_pixels':int(len(x)),**evaluate(model,held,.85)}
    out=Path('tmp/sparse_font_ablation');out.mkdir(parents=True,exist_ok=True);(out/'report.json').write_text(json.dumps(results,indent=2),encoding='utf-8');print(json.dumps(results,indent=2))
if __name__=='__main__':main()
