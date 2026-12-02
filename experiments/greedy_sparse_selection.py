# -*- coding: utf-8 -*-
"""Research-only greedy sparse-family selection; requires a fresh holdout later."""
from pathlib import Path
import json,numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from experiments.pixel_edge_cooltype import load_font_samples,load_sparse_font_samples,evaluate
from utils.font_registry import get_font_path

def main():
 root=Path('tmp/cooltype_glyph_grid');sr=Path('tmp/cooltype_sparse')
 full=[('photoshop_smooth.png','2v_CCWildWordsRoman'),('photoshop_arial_smooth.png','ArialMT'),('photoshop_comic_smooth.png','ComicSansMS'),('photoshop_impact_smooth.png','Impact'),('photoshop_times_smooth.png','TimesNewRomanPSMT'),('photoshop_verdana_smooth.png','Verdana'),('photoshop_trebuchet_smooth.png','TrebuchetMS'),('photoshop_calibri_smooth.png','Calibri')]
 candidates=[('photoshop_cambria.png','Cambria'),('photoshop_tahoma.png','Tahoma'),('photoshop_segoe.png','SegoeUI'),('photoshop_courier.png','CourierNewPSMT')]
 base=[load_font_samples(root/f,get_font_path(n),True) for f,n in full];pool={n:load_sparse_font_samples(sr/f,get_font_path(n),True) for f,n in candidates};held=load_font_samples(root/'photoshop_georgia_smooth.png',get_font_path('Georgia'),False)
 selected=[];history=[]
 while pool:
  trials={}
  for name,data in pool.items():
   sets=base+[pool_name for selected_name,pool_name in selected]+[data];x=np.concatenate([s[0] for s in sets]);y=np.concatenate([s[1] for s in sets])
   model=HistGradientBoostingClassifier(max_iter=220,learning_rate=.08,max_leaf_nodes=7,l2_regularization=.3,class_weight='balanced',random_state=42).fit(x,y);trials[name]=evaluate(model,held,.85)
  winner=max(trials,key=lambda n:(trials[n]['collision_decision_agreement'],trials[n]['binary_iou']));selected.append((winner,pool.pop(winner)));history.append({'winner':winner,'trials':trials})
 report={'warning':'Georgia used for research selection; validate selected subset on a fresh font','order':[n for n,_ in selected],'history':history};out=Path('tmp/greedy_sparse_selection');out.mkdir(parents=True,exist_ok=True);(out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
