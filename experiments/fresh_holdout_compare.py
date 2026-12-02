# -*- coding: utf-8 -*-
from pathlib import Path
import json,numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from experiments.pixel_edge_cooltype import load_font_samples,load_sparse_font_samples,evaluate
from utils.font_registry import get_font_path

def main():
 root=Path('tmp/cooltype_glyph_grid');sr=Path('tmp/cooltype_sparse')
 full=[('photoshop_smooth.png','2v_CCWildWordsRoman'),('photoshop_arial_smooth.png','ArialMT'),('photoshop_comic_smooth.png','ComicSansMS'),('photoshop_impact_smooth.png','Impact'),('photoshop_times_smooth.png','TimesNewRomanPSMT'),('photoshop_verdana_smooth.png','Verdana'),('photoshop_trebuchet_smooth.png','TrebuchetMS'),('photoshop_calibri_smooth.png','Calibri')]
 sparse={'Cambria':('photoshop_cambria.png','Cambria'),'Tahoma':('photoshop_tahoma.png','Tahoma'),'SegoeUI':('photoshop_segoe.png','SegoeUI'),'CourierNewPSMT':('photoshop_courier.png','CourierNewPSMT')}
 base=[load_font_samples(root/f,get_font_path(n),True) for f,n in full];data={key:load_sparse_font_samples(sr/f,get_font_path(n),True) for key,(f,n) in sparse.items()};held=load_font_samples(root/'photoshop_bookman_smooth.png',get_font_path('BookmanOldStyle'),False)
 configs={'all_four':['Cambria','Tahoma','SegoeUI','CourierNewPSMT'],'selected_three':['Tahoma','Cambria','CourierNewPSMT']};results={}
 for name,names in configs.items():
  sets=base+[data[n] for n in names];x=np.concatenate([s[0] for s in sets]);y=np.concatenate([s[1] for s in sets]);m=HistGradientBoostingClassifier(max_iter=220,learning_rate=.08,max_leaf_nodes=7,l2_regularization=.3,class_weight='balanced',random_state=42).fit(x,y);results[name]=evaluate(m,held,.85)
 report={'held_out_font':'BookmanOldStyle','configs':results};out=Path('tmp/fresh_holdout_compare');out.mkdir(parents=True,exist_ok=True);(out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
