import unittest
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from m0 import estimate, ANCHOR, RATE
from usdjpy_ois_dashboard import snapshot, BLOCKED

class Tests(unittest.TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2021-01-04","2026-12-28")
        i = np.arange(len(self.days))
        d = self.days.strftime("%Y-%m-%d")
        x = 2+.3*np.sin(i/17)
        self.df = pd.DataFrame(dict(date=d, observed_utc=d+"T15:00:00Z",
            available_utc=d+"T16:00:00Z", source="fixture",quality="verified",
            sofr_ois_2y_pct=x+.2*np.cos(i/9), tona_ois_2y_pct=.2*np.cos(i/9),
            usdjpy=120*np.exp(.06*x+.003*np.cos(i/3))))
        self.cut = "2026-12-29T00:00:00Z"

    def run_model(self, df):
        return estimate(df,self.cut,"fixture")

    def test_math(self):
        r,o = self.run_model(self.df)
        a = self.days.get_loc(ANCHOR)
        x = np.diff(self.df[RATE[0]]-self.df[RATE[1]])
        y = np.diff(np.log(self.df.usdjpy))
        b = np.linalg.lstsq(x[:a,None],y[:a],rcond=None)[0][0]
        self.assertAlmostEqual(b,r["beta_per_percentage_point"])
        np.testing.assert_allclose(o.fair_value,self.df.usdjpy[a]*np.cumprod(np.exp(b*x[a:])))
        self.assertEqual(o.z60.isna().sum(),59)
        e=y-b*x
        for h in (1,20,60):
            base = np.convolve(e[:a],np.ones(h),"valid")
            self.assertAlmostEqual(o[f"z{h}"].iloc[-1],(sum(e[-h:])-base.mean())/base.std(ddof=1))
        self.assertAlmostEqual(r["daily_r2_vs_zero"],1-sum(e[a:]**2)/sum(y[a:]**2))
        self.df.loc[len(self.df)-1,"usdjpy"] += 3
        r2,o2 = self.run_model(self.df)
        self.assertEqual(r2["beta_per_percentage_point"],r["beta_per_percentage_point"])
        pd.testing.assert_frame_equal(o.iloc[:-1],o2.iloc[:-1])

    def test_reject(self):
        for bad in (self.df.drop(self.days.get_loc(ANCHOR)),self.df.iloc[:-20],
                    self.df.assign(quality="sample"), self.df.assign(source="other"),
                    self.df.assign(tona_ois_2y_pct=1.08),self.df.assign(sofr_ois_2y_pct=.036),
                    self.df.assign(usdjpy=np.nan),pd.concat([self.df,self.df.tail(1)]),
                    self.df.assign(available_utc="2030-01-01T12:00:00Z")):
            with self.assertRaises(ValueError):
                self.run_model(bad)

    def test_dashboard(self):
        now = datetime(2026,12,29,tzinfo=timezone.utc)
        def feed(t):
            if t=="SOFR":
                raise RuntimeError()
            return pd.Series([3.,4.],index=pd.to_datetime(["2026-12-25","2026-12-27"]))
        row=snapshot(now,feed)
        self.assertFalse(row["signal_valid"])
        self.assertTrue(all(row[k] is None for k in BLOCKED))
        self.assertIsNone(row["SOFR"])
        self.assertEqual(row["USDJPY_date"],"2026-12-25")
        self.assertEqual(row["US2Y_treasury"],.04)
