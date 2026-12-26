"""Evaluation control only. Predicted packets do not use this file."""
from detect import *
for row in json.loads(Path('inputs.json').read_text()):
    if row['set']!='NUDT':continue
    gt=np.asarray(Image.open(Path('../server96')/row['path'].replace('/image/','/mask/')).convert('L'))>0
    region,_=rectangles(gt)
    save(Path('maps/NUDT')/str(row['i'])/'gt_quality.png',(45+50*region).astype('uint8'))
