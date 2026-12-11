import csv
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import checkdam_cascade as c  # noqa: E402

DEMO = os.path.join(ROOT, 'examples', 'demo_dams.csv')
HEAD = ['坝号', '坝名', '下游坝号', '坝控面积km2', '总库容万m3', '已淤积库容万m3', '蓄水量万m3',
        '拦泥库容万m3', '有溢洪道', '溢洪道最大泄量m3s', '放水能力m3s', '下游有人']


def opts(**kw):
    o = dict(h24=50.0, cv=0.5, cscv=3.5, alpha=0.5, sed_ratio=0.0, flood_hours=6.0, mode='breach',
             out='out', strict=False)
    o.update(kw)
    return SimpleNamespace(**o)


def write(rows):
    fd, path = tempfile.mkstemp(suffix='.csv')
    os.close(fd)
    with open(path, 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(HEAD)
        for r in rows:
            w.writerow(r + [''] * (len(HEAD) - len(r)))
    return path


class TestPearson3(unittest.TestCase):
    # 皮尔逊Ⅲ型离均系数 Φp 表（水文统计教材通用表）的几个值
    def test_phi_table(self):
        self.assertAlmostEqual(c.phi_p(1.0, 0.01), 3.02, places=2)
        self.assertAlmostEqual(c.phi_p(2.0, 0.01), 3.61, places=2)
        self.assertAlmostEqual(c.phi_p(2.0, 0.5), -0.31, places=2)
        self.assertAlmostEqual(c.phi_p(3.0, 0.001), 7.15, places=2)
        self.assertAlmostEqual(c.phi_p(0.0, 0.01), 2.33, places=2)

    def test_phi_negative_skew(self):
        # 负偏：Φ(-Cs, p) = -Φ(Cs, 1-p)；Cs=0.5 时 P=99% 表值 -1.96，所以 Cs=-0.5、P=1% 是 1.96
        self.assertAlmostEqual(c.phi_p(-0.5, 0.01), 1.96, delta=0.01)
        self.assertAlmostEqual(c.phi_p(0.5, 0.01), 2.69, delta=0.01)

    def test_period_inverse(self):
        for t in (5, 20, 100, 300):
            h = c.kp(0.55, 0.55 * 3.5, t) * 50
            back, flag = c.period_of(h, 50, 0.55, 0.55 * 3.5)
            self.assertEqual(flag, '')
            self.assertAlmostEqual(back, t, delta=t * 0.001)

    def test_period_bounds(self):
        self.assertEqual(c.period_of(0, 50, 0.5, 1.75), (1.0, '<'))
        self.assertEqual(c.period_of(10000, 50, 0.5, 1.75)[1], '>')


class TestGrade(unittest.TestCase):
    def test_table_521(self):
        self.assertEqual(c.grade_of(100)['规模'], '大(1)型')
        self.assertEqual(c.grade_of(99.9)['级别'], 2)
        self.assertEqual(c.grade_of(50)['规模'], '大(2)型')
        self.assertEqual(c.grade_of(10)['规模'], '中型')
        self.assertEqual(c.grade_of(9.99)['级别'], 4)
        self.assertEqual(c.grade_of(500)['规模'], '大(1)型')  # 第5.2.6条是“大于500”
        self.assertIsNone(c.grade_of(500.1))

    def test_raise_one(self):
        self.assertEqual(c.grade_of(30, raise_one=True)['级别'], 2)
        self.assertEqual(c.grade_of(5, raise_one=True)['级别'], 4)  # 5.2.2 只说 2、3 级

    def test_table_524(self):
        self.assertEqual(c.FLOOD_STD[1], (30, 50, 300, 500))
        self.assertEqual(c.FLOOD_STD[4], (10, 20, 30, 50))


class TestRouting(unittest.TestCase):
    def test_flood_volume_units(self):
        # 0.5 × 100 mm × 1 km² = 50000 m³ = 5 万 m³
        self.assertAlmostEqual(c.flood_volume(0.5, 100, 1), 5.0)

    def test_single_dam_critical_rain(self):
        p = write([['A', 'A', '', '1', '8', '3', '0']])
        dams, order = c.load_dams(p, opts())
        self.assertAlmostEqual(c.critical_rain(dams, order, 'A', opts()), 100.0, delta=0.01)

    def test_cascade_breach_adds_stored_water(self):
        p = write([['U', 'U', 'D', '1', '2', '1', '0.5'], ['D', 'D', '', '3', '30', '10', '0']])
        dams, order = c.load_dams(p, opts())
        self.assertEqual(order, ['U', 'D'])
        self.assertAlmostEqual(dams['D'].local_area, 2.0)
        res = c.route(dams, order, {'U': 40, 'D': 40}, opts())
        self.assertEqual(res['U']['状态'], '漫顶溃决')
        # U 入库 0.1×0.5×40×1=2，溃决下泄 2 + 原蓄水 0.5
        self.assertAlmostEqual(res['U']['下泄万m3'], 2.5)
        self.assertAlmostEqual(res['D']['入库万m3'], 2.5 + 4.0)
        self.assertEqual(res['D']['上游溃决链'], ['U'])

    def test_held_upstream_absorbs_chain(self):
        p = write([['A', 'A', 'B', '1', '2', '1.9', '0'], ['B', 'B', 'C', '2', '50', '0', '0'],
                   ['C', 'C', '', '3', '5', '0', '0']])
        dams, order = c.load_dams(p, opts())
        res = c.route(dams, order, {k: 60 for k in dams}, opts())
        self.assertEqual(res['A']['状态'], '漫顶溃决')
        self.assertEqual(res['B']['状态'], '拦住')
        self.assertEqual(res['C']['上游溃决链'], [])
        self.assertAlmostEqual(res['C']['上游来水万m3'], 0.0)

    def test_spill_mode_only_excess(self):
        p = write([['U', 'U', 'D', '1', '2', '1', '0'], ['D', 'D', '', '3', '30', '10', '0']])
        dams, order = c.load_dams(p, opts(mode='spill'))
        res = c.route(dams, order, {'U': 40, 'D': 40}, opts(mode='spill'))
        self.assertEqual(res['U']['状态'], '漫顶')
        self.assertAlmostEqual(res['U']['下泄万m3'], 1.0)

    def test_spillway_release(self):
        # W=1 万m³、T=6h → Qp=2×10000/21600≈0.926 m³/s；q=0.5 → 泄走 0.54
        self.assertAlmostEqual(c.spill_release(1.0, 0.5, 6), 0.5 / (2e4 / 21600), places=6)
        self.assertEqual(c.spill_release(1.0, 5, 6), 1.0)
        self.assertEqual(c.spill_release(1.0, None, 6), 0.0)

    def test_full_dam_no_rain_not_breach(self):
        # 上游蓄满（剩余库容 0），不下雨时不该算溃决，也不该让下游临界雨量变成 0
        p = write([['U', 'U', 'D', '1', '2', '1', '1'], ['D', 'D', '', '2', '3', '2.9', '0']])
        dams, order = c.load_dams(p, opts())
        res = c.route(dams, order, {'U': 0, 'D': 0}, opts())
        self.assertEqual(res['U']['状态'], '满库')
        self.assertEqual(res['D']['上游溃决链'], [])
        self.assertGreater(c.critical_rain(dams, order, 'D', opts()), 0)

    def test_spillway_waits_for_sill(self):
        # 拦泥库容 10、已淤 4：堰顶以下还空 6 万m³，来水 5 万m³ 不该从溢洪道泄
        p = write([['A', 'A', '', '1', '20', '4', '0', '10', '是', '100']])
        dams, order = c.load_dams(p, opts())
        res = c.route(dams, order, {'A': 100}, opts())
        self.assertAlmostEqual(res['A']['下泄万m3'], 0.0)

    def test_raise_one_not_large(self):
        p = write([['A', 'A', '', '1', '30', '0', '0', '', '否']])
        with open(p, 'a', encoding='utf-8') as fh:
            pass
        dams, _ = c.load_dams(p, opts())
        self.assertFalse(dams['A'].grade['规模'].startswith('大'))

    def test_negative_cscv_rejected(self):
        self.assertEqual(c.main(['check', DEMO, '--cscv', '-1', '--out', tempfile.mkdtemp()]), 2)

    def test_cycle_and_area_errors(self):
        p = write([['A', 'A', 'B', '1', '2'], ['B', 'B', 'A', '2', '5']])
        with self.assertRaises(ValueError):
            c.load_dams(p, opts())
        p = write([['A', 'A', 'B', '3', '2'], ['B', 'B', '', '2', '5']])
        with self.assertRaises(ValueError):
            c.load_dams(p, opts())
        p = write([['A', 'A', 'X', '1', '2']])
        with self.assertRaises(ValueError):
            c.load_dams(p, opts())


class TestCli(unittest.TestCase):
    def test_check_demo(self):
        out = tempfile.mkdtemp()
        rc = c.main(['check', DEMO, '--h24', '50', '--cv', '0.55', '--alpha', '0.55', '--out', out])
        self.assertEqual(rc, 0)
        with open(os.path.join(out, 'check.csv'), encoding='utf-8-sig') as fh:
            rows = {r['坝号']: r for r in csv.DictReader(fh)}
        self.assertEqual(rows['D1']['规模'], '大(1)型')
        self.assertIn('7.1.4', rows['D5']['问题'])
        self.assertIn('第7.1.5条的7天', rows['D5']['问题'])
        self.assertEqual(rows['D2']['设计洪水放空天数'], '设计洪水下即漫顶')
        self.assertIn('50%', rows['D3']['问题'])  # 淤满 100% 时 50% 那条也要出
        self.assertIn('4.1.3', rows['D3']['问题'])
        self.assertIn('50%', rows['D7']['问题'])
        with open(os.path.join(out, 'check.md'), encoding='utf-8') as fh:
            md = fh.read()
        self.assertIn('预警分级', md)
        rc = c.main(['check', DEMO, '--out', out, '--strict'])
        self.assertEqual(rc, 1)

    def test_forecast_demo(self):
        out = tempfile.mkdtemp()
        rc = c.main(['forecast', DEMO, '--rain24', '90', '--h24', '50', '--cv', '0.55', '--alpha', '0.55',
                     '--out', out])
        self.assertEqual(rc, 0)
        with open(os.path.join(out, 'forecast.csv'), encoding='utf-8-sig') as fh:
            rows = {r['坝号']: r for r in csv.DictReader(fh)}
        self.assertEqual(rows['D2']['状态'], '漫顶溃决')
        self.assertEqual(rows['D5']['状态'], '拦住')
        self.assertEqual(rows['D1']['上游链'], 'D2、D3')  # D5 拦住了，D6、D7 的水没冲到 D1
        self.assertEqual(rows['D4']['级别'], '危险')  # 90 / 90.9 = 99%，还没漫顶
        self.assertEqual(rows['D5']['级别'], '警戒')
        self.assertEqual(rows['D1']['级别'], '关注')

    def test_forecast_missing_rain(self):
        self.assertEqual(c.main(['forecast', DEMO, '--out', tempfile.mkdtemp()]), 2)

    def test_template(self):
        p = os.path.join(tempfile.mkdtemp(), 't.csv')
        self.assertEqual(c.main(['template', p]), 0)
        dams, _ = c.load_dams(p, opts())
        self.assertEqual(dams, {})


if __name__ == '__main__':
    unittest.main()
