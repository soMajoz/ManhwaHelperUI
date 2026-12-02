# -*- coding: utf-8 -*-
"""HistGradientBoosting capacity ablation on the frozen 12-font corpus."""
from pathlib import Path
import json
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from experiments.pixel_edge_cooltype import load_font_samples,load_sparse_font_samples,evaluate
from utils.font_registry import get_font_path

def main():
 root=Path('tmp/cooltype_glyph_grid');sr=Path('tmp/cooltype_sparse')
 full=[('photoshop_smooth.png','2v_CCWildWordsRoman'),('photoshop_arial_smooth.png','ArialMT'),('photoshop_comic_smooth.png','ComicSansMS'),('photoshop_impact_smooth.png','Impact'),('photoshop_times_smooth.png','TimesNewRomanPSMT'),('photoshop_verdana_smooth.png','Verdana'),('photoshop_trebuchet_smooth.png','TrebuchetMS'),('photoshop_calibri_smooth.png','Calibri')]
 sparse=[('photoshop_cambria.png','Cambria'),('photoshop_tahoma.png','Tahoma'),('photoshop_segoe.png','SegoeUI'),('photoshop_courier.png','CourierNewPSMT')]
 ds=[load_font_samples(root/f,get_font_path(n),True) for f,n in full]+[load_sparse_font_samples(sr/f,get_font_path(n),True) for f,n in sparse]
 x=np.concatenate([d[0] for d in ds]);y=np.concatenate([d[1] for d in ds]);held=load_font_samples(root/'photoshop_georgia_smooth.png',get_font_path('Georgia'),False)
 configs=[('leaves7',7,20,.3),('leaves15',15,20,.3),('leaves31_smooth',31,100,1.0)]
 results={}
 for name,leaves,min_leaf,l2 in configs:
  model=HistGradientBoostingClassifier(max_iter=220,learning_rate=.08,max_leaf_nodes=leaves,min_samples_leaf=min_leaf,l2_regularization=l2,class_weight='balanced',random_state=42).fit(x,y)
  results[name]=evaluate(model,held,.85)
 out=Path('tmp/learner_ablation');out.mkdir(parents=True,exist_ok=True);(out/'report.json').write_text(json.dumps(results,indent=2),encoding='utf-8');print(json.dumps(results,indent=2))
if __name__=='__main__':main()
