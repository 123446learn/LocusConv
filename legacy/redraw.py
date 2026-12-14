"""Render publication figures from bundled numerical records and display windows."""
from pathlib import Path
import os
B=Path(__file__).resolve().parents[1]
os.environ['CONTACT_STUDY']=str(B)
os.environ.setdefault('CONTACT_FIGURES',str(B/'computed/figures'))
if __name__=='__main__':
    from figures import fig1,fig4,supplementary_maps
    from architecture import fig2
    from evidence import fig3,fig5
    from local_figure import fig6
    import subprocess,sys
    for fn in [fig1,fig2,fig3,fig4,fig5,fig6,supplementary_maps]:fn()
    subprocess.run([sys.executable,'-B',str(B/'code/map_appendix.py')],check=True)
    from nested_maps import plot
    plot()
    for n in range(1,7):assert (Path(os.environ['CONTACT_FIGURES'])/f'Figure_{n}.pdf').is_file()
    for n in range(1,17):assert (Path(os.environ['CONTACT_FIGURES'])/f'supplement/Figure_S{n}.pdf').is_file()
    print('Rendered all 22 figures')
