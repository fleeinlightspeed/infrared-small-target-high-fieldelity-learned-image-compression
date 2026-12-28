"""Make a self-contained bilingual vector figure set with aggregate source tables."""
import argparse
from pathlib import Path
import tempfile

from dynamic_figures import render
from package_dynamic_study import Archive, TABLE


NOTES = """# FTIC-L · 动态潜变量策略 / Dynamic latent policy

每图提供中英文 SVG，所有文字与标记均可编辑。推荐使用 Noto Sans CJK SC 和 Arial 或 Liberation Sans。配套 CSV 在 data 下。按真实目标像素汇总亮度平方误差再换算成 PSNR。除特别说明外，区间按图配对重采样 5,000 次。原始 L 指同一图像同一量化下的未修正文件。

Both languages use editable SVG text. Recommended fonts are Noto Sans CJK SC and Arial or Liberation Sans. See data for the aggregate tables. Target PSNR pools luma squared error over annotated pixels. Intervals use 5,000 paired image bootstrap samples. L is the unedited file of the same image at the corresponding quantization step.

1. **method**　一次策略前向产生打分系数，之后按状态更新。序列操作和文件检查仍需执行。

   One policy pass produces score coefficients. Sequential updates and file checks still run.
2. **results**　主域质量、计算量和配置对照。编码时间使用缓存预测。

   Quality and compute on NUDT-SIRST. Encoding time uses cached predictions.
3. **choices**　固定路径与可行集，对比冻结部分动态特征时的首选。

   Conditional choice changes when resetting signals on the original path and feasible set.
4. **adoption**　按是否交付修改分解最终误差差异。这是事后分组。

   Post-hoc decomposition by whether each method delivers an edited file.
5. **rates**　完整文件与目标质量的六个实测点。上限仅相对同档 L。

   Six complete-file measurements. Each byte cap is relative to the L file at that step.
6. **transfer**　固定策略与检测器的迁移。按交并比分组只作诊断。

   Transfer with a fixed policy and detector. Mask overlap strata are descriptive.

7. **edges**　预测扩框外沿与附近的差分误差。以同图 L 为参照，事后对齐框线测量。

   Local contrast error changes at and near the predicted box. Post-hoc measurement relative to L.

NUDT-SIRST 主评测已在项目历史研究中使用。IRSTD-1K 使用 201 张测试图，SIRST 使用项目内 34 张验证图。逐图均保留回退。

NUDT-SIRST evaluation data were used in prior project studies. IRSTD-1K uses 201 test images and SIRST uses a local 34-image validation split. Fallbacks remain in every comparison.
"""


def run(out):
    archive = Archive(out,'ftic-dynamic-figures')
    archive.add('README.md',NOTES.encode())
    with tempfile.TemporaryDirectory() as folder:
        generated = Path(folder)
        render(TABLE,generated)
        figures = sorted(generated.glob('*.svg'))
        assert len(figures)==14
        for item in figures:
            assert item.read_bytes()==(TABLE/'figures'/item.name).read_bytes()
            archive.add(item.name,item)
        for key in ('test/contrasts','test/summary','test/adoption','mechanism/conditional',
                    'mechanism/alternatives','support/support','IRSTD-1K/contrasts','SIRST/contrasts',
                    'rates/points','rates/pchip','seam/profile','seam/summary'):
            archive.add('data/'+key+'.csv', TABLE/(key+'.csv'))
        archive.save()


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args().out)
