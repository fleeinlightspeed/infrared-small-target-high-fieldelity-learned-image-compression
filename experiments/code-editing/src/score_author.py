"""Offline decoding and GT metrics for the released SGA component on infrared."""
from pack_author import XuCoder
from score import *
from perception import network
@torch.no_grad()
def audit(name,steps):
 root=HERE/'runs/Author'
 packets=json.loads((root/(name[:-4]+f'_{steps}_packets.json')).read_text())
 cd=XuCoder(Model('B'));x,c,_=Images().read([name])
 dists=network();mask=Labels().get(name)
 rows=[]
 for item in packets:
  b=(root/item['file']).read_bytes();assert sha(b)==item['sha']
  q,r,y,_,_=cd.decode(b)
  stats,objects=metrics(x,c,y,mask)
  row=dict(**item,**stats,dists=dists(x,y).item(),target=10*math.log10(65025*stats['target_px']/stats['target_sse']),bg=10*math.log10(65025*(65536-stats['target_px'])/stats['bg_sse']))
  rows.append(row)
  print(item['file'],item['bytes'],round(row['target'],4),round(row['bg'],4),round(row['dists'],5))
 rows_csv(root/(name[:-4]+f'_{steps}_metrics.csv'),rows)
if __name__=='__main__':audit(sys.argv[1],int(sys.argv[2]))
