import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from training_queue import actor_gae,balance

class LearningSignals(unittest.TestCase):
    def test_credit_by_seat(self):
        rows=[dict(side=s,preview=False,value=.5,score=float(s==1)) for s in (1,2,1)]
        rows.insert(0,dict(preview=True))
        actor_gae(rows,.5)
        self.assertEqual([r.get('gae') for r in rows],[None,.25,-.5,.5])
        with self.assertRaises(ValueError):actor_gae(rows,1.1)

    def test_balance(self):
        rows=[dict(phase=p,regular=True,gae=1.) for p in ['behind','ahead']+['level']*6]
        rows.append(dict(regular=False,gae=2.))
        balance(rows,True)
        self.assertGreater(rows[0]['gae'],rows[2]['gae'])
        self.assertAlmostEqual(sum(r['gae'] for r in rows),10.)
        self.assertEqual(rows[-1]['gae'],2.)
        with self.assertRaises(ValueError):balance(rows[:1],True)
