"""Run the original v11 core tests with a bounded-memory exact distance table."""
import argparse
import runpy
from exact_table import ROOT, cube2, load_table

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--table-cache', default=None)
    args = parser.parse_args()
    table = load_table(args.table_cache)
    original_init = cube2.DistanceTable.__init__
    def cached_init(self, verbose=True):
        self.__dict__.update(table.__dict__)
    cube2.DistanceTable.__init__ = cached_init
    try:
        runpy.run_path(str(ROOT / 'code/cube2mid_v11/test_cube2.py'), run_name='__main__')
    finally:
        cube2.DistanceTable.__init__ = original_init
