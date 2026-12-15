import unittest
from study import *
from followup import verbal

HERE = Path(__file__).resolve().parent


class Checks(unittest.TestCase):
    def test_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = tmp+'/test'
            subprocess.run(['g++', '-O2', str(HERE/'worker.cpp'), '-o', exe], check=True)
            def run(k):
                return np.loadtxt(subprocess.check_output([exe,'700000','500',str(k)]).splitlines(),delimiter=',',dtype=int)
            x = run(0)
            for k in range(2,8):
                np.testing.assert_array_equal(run(k), x[:, :1+2*k])
                expected = (x[:, 2*k-1]==0) | (x[:, 14+2*(8-k)-1]==0)
                np.testing.assert_array_equal(expected, Paths(x).value(k-2))

    def test_prefix(self):
        x = np.ones((3,27),dtype=int)
        for j in range(5):
            alt=x.copy()
            alt[:, 5+2*j:]=0
            np.testing.assert_array_equal(Paths(x).features(j), Paths(alt).features(j))

    def test_scores(self):
        x=np.loadtxt(HERE/'heldout.csv',delimiter=',',skiprows=1,dtype=int)
        self.assertEqual(len(set(x[:,0])),20000)
        data=json.loads((HERE/'results.json').read_text())
        for j, name in enumerate(['endpoint','local','time','reactive']):
            a=x[:,7+j]
            self.assertTrue(((2<=a)&(a<=7)).all())
            for k,v in stats(x[np.arange(len(x)),a-1],x[:,6]).items():
                self.assertEqual(data[name][k],v)

    def test_agent(self):
        cards=np.loadtxt(HERE/'cards.txt',dtype=int)
        x=np.loadtxt(HERE/'pilot.csv',delimiter=',',skiprows=1,dtype=int)
        np.testing.assert_array_equal(verbal(cards[:,3],cards[:,4]),x[:,2]==2)
        self.assertEqual(np.where(x[:,2]==2,x[:,3],x[:,4]).sum(),35)
