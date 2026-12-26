"""Generate import-compatible code without modifying the upstream source trees."""
from pathlib import Path
import re
dst=Path('ported')
dst.mkdir(exist_ok=True)
k=Path('src/kao/compressai')
layers=(k/'layers/layers.py').read_text().replace('from .gdn import GDN','from compressai.layers import GDN')
(dst/'klayers.py').write_text(layers)
code=(k/'models/tic_promptmodel.py').read_text()
code=code.replace('from compressai.layers import RSTB','from .klayers import RSTB')
code=code.replace('from .utils import conv, deconv, update_registered_buffers, Demultiplexer, Multiplexer','from compressai.models.utils import conv, deconv, update_registered_buffers').replace('from click import prompt','')
(dst/'kao.py').write_text(code)
j=Path('src/jin')
code=(j/'model_tic.py').read_text()
code=re.sub(r'^(import (clip|matplotlib).*|from (lseg|matplotlib).*)$','',code,flags=re.M)
code=code[:code.index('        self.net_lseg = LSegNet(')]+code[code.index('        self.cosine_similarity ='):]
code=code.replace('from RSTB import','from .RSTB import')
(dst/'jin.py').write_text(code)
(dst/'RSTB.py').write_text((j/'RSTB.py').read_text())
