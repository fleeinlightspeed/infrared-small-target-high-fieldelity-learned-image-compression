"""Fetch public inputs only. Place the project's own L.pt in cache if using L."""
import argparse,shutil,hashlib,zipfile,io,urllib.request
from pathlib import Path
here=Path(__file__).resolve().parents[1]
dest=here/'cache';dest.mkdir(exist_ok=True)
B='bmshj2018-hyperprior-1-7eb97409.pth.tar'
V='vgg16-397923af.pth'
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def get(name,sha,url,alt=None):
 path=dest/name
 if not path.exists():
  if alt and alt.exists():path=alt
  else:
   tmp=path.with_name(name+'.part')
   print('Downloading public data',name,flush=True)
   req=urllib.request.Request(url,headers={'User-Agent':'Compression experiment'})
   with urllib.request.urlopen(req,timeout=150) as src,tmp.open('wb')as f:shutil.copyfileobj(src,f)
   if digest(tmp)!=sha:raise ValueError('Check downloaded file '+name)
   tmp.replace(path)
 assert digest(path)==sha,name
 return path
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--balle',action='store_true')
 p.add_argument('--perception',action='store_true')
 p.add_argument('--kodak',action='store_true')
 p.add_argument('--data',action='store_true')
 p.add_argument('--detector',action='store_true')
 p.add_argument('--dna',action='store_true')
 a=p.parse_args()
 if a.dna:get('dna-official.pt','beb41f3e2c7cc3c159e66a2dd5c9c99bfef615f258e5a9b65ace94182b6637e1','https://drive.usercontent.google.com/download?id=1NDvjOiWecfWNPaO12KeIgiJMTKSFS6wj&export=download&confirm=t')
 if a.detector:
  get('MSHNet.py','2cb87bbc2c8cd6d7053df9ffb4c0ea7f01acf65c4d1750dd93ac639a94e44c0e','https://raw.githubusercontent.com/ying-fu/MSHNet/46cdfd46802629da51f70124662af7335be74b56/model/MSHNet.py')
  get('NUDT.pt','16df487cba46577d8ace25e6a114e9310e86040ee79337a03fafeb83ccf6a0fa','https://drive.usercontent.google.com/download?id=1uczanUIHePZqJA79RZu25fv9FNSHSDQZ&export=download&confirm=t')
 if a.balle:get(B,'7eb97409f2dcdd46afdd3cab13d288b76aa787dc74cfc4794988aa7504bb71fe','https://compressai.s3.amazonaws.com/models/v1/'+B)
 if a.perception:get(V,'397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0','https://download.pytorch.org/models/'+V)
 if a.kodak:get('kodim01.png','a56e27cbf5f843c048b6af1d6e090760e9c92fadba88b7dee0205918a37523bd','https://r0k.us/graphics/kodak/kodak/kodim01.png')
 if a.data:
  path=get('published.zip','45bb0f23a6cdf864154220806e55aecb8743a30c37dc9eb5910ee2c9bb20db0e','https://drive.usercontent.google.com/download?id=1LscYoPnqtE32qxv5v_dB4iOF4dW3bxL2&export=download&confirm=t',here.parent/'roi3/published.zip')
  inp=here/'inputs'
  names=(inp/'test.txt').read_text().splitlines()
  train=(inp/'train.txt').read_text().splitlines()[:16]
  with zipfile.ZipFile(path) as main:sub=zipfile.ZipFile(io.BytesIO(main.read('NUDT-SIRST.zip')))
  for filename,folder,n in [('raw.zip','images',names+train),('gt.zip','masks',names)]:
   result=inp/filename
   if not result.exists():
    tmp=inp/(filename+'.part')
    with zipfile.ZipFile(tmp,'w')as z:
     for name in n:z.writestr(name,sub.read(folder+'/'+name))
    tmp.replace(result)
   with zipfile.ZipFile(result)as z:
    assert sorted(z.namelist())==sorted(n) and all(z.read(name)==sub.read(folder+'/'+name)for name in n)
  print('Verified',len(names),'test frames and',len(train),'training inputs.')
 print('Public inputs verified.')
if __name__=='__main__':main()
