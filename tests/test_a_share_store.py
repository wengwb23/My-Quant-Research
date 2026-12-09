"""Economic/timing invariants for the research data access layer."""
from pathlib import Path
import sys,json,tempfile,unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import pandas as pd
import numpy as np
from a_share_store import AShareStore

class StoreTest(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.project=Path(self.tmp.name);self.root=self.project/'store';self.root.mkdir();bars=self.project/'bars/year=2020/month=01';bars.mkdir(parents=True)
  z=pd.DataFrame(dict(ts_code=['000001.SZ']*3,date=pd.to_datetime(['2020-01-02','2020-01-03','2020-01-06']),open=[100.,50.,100.],high=[100.,50.,100.],low=[100.,50.,100.],close=[100.,50.,100.],pre_close=[100.,50.,100.],adj_factor=[1.,2.,10.]))
  self.bars=bars/'part.parquet';z.to_parquet(self.bars,index=False)
  f=pd.DataFrame(dict(ts_code=['000001.SZ']*3+['000002.SZ'],ann_date=['20191020','20200102','20200102','20200201'],end_date=['20190930','20191231','20191231','20191231'],roe=[1.,2.,3.,4.]))
  f.to_parquet(self.project/'f.parquet',index=False)
  pd.DataFrame(dict(ts_code=['000001.SZ','000002.SZ','000003.SZ'],list_date=['20100101','20220101','20100101'],delist_date=[None,None,'20190101'],name=['CURRENT','FUTURE','DELISTED'])).to_parquet(self.project/'s.parquet',index=False)
  pd.DataFrame(dict(ts_code=['000001.SZ']*3,in_date=['20100101','20200103','20100101'],out_date=[None,None,'20200103'],l1_code=['old','new','expired'])).to_parquet(self.project/'i.parquet',index=False)
  tables=dict(bars='bars',financials='f.parquet',guidance='f.parquet',securities='s.parquet',industry='i.parquet')
  (self.root/'latest.json').write_text(json.dumps(dict(tables=tables)),encoding='utf-8');self.store=AShareStore(self.root,self.project)
 def tearDown(self):self.tmp.cleanup()
 def test_split_adjustment_keeps_raw_and_uses_known_anchor(self):
  z=self.store.adjusted_prices('000001.SZ','2020-01-02','2020-01-03',method='qfq')
  self.assertEqual(z.close.tolist(),[100.,50.]);np.testing.assert_allclose(z.adjusted_close,[50.,50.])
  self.assertTrue(z.date.le('2020-01-03').all())
 def test_future_anchor_and_implicit_anchor_rejected(self):
  with self.assertRaises(ValueError):self.store.adjusted_prices(end='2020-01-03',method='qfq',anchor='2020-01-06')
  with self.assertRaises(ValueError):self.store.adjusted_prices(method='qfq')
 def test_missing_factor_blocks_adjustment_but_preserves_raw(self):
  z=pd.read_parquet(self.bars);z.loc[0,'adj_factor']=np.nan;z.to_parquet(self.bars,index=False)
  self.assertEqual(len(self.store.bars()),3)
  with self.assertRaises(ValueError):self.store.adjusted_prices()
 def test_future_announcements_excluded_and_versions_not_chosen_arbitrarily(self):
  z=self.store.financials(as_of='2020-01-03');self.assertEqual(len(z),3);self.assertNotIn('000002.SZ',z.ts_code.tolist())
  with self.assertRaises(ValueError):self.store.financials(as_of='2020-01-03',latest=True)
  old=self.store.financials(as_of='2019-12-31',latest=True);self.assertEqual(old.roe.tolist(),[1.])
  with self.assertRaises(ValueError):self.store.financials()
 def test_listing_dates_and_conservative_industry_boundaries(self):
  self.assertEqual(self.store.securities('2020-01-03').ts_code.tolist(),['000001.SZ'])
  self.assertEqual(self.store.industry_members('2020-01-03').l1_code.tolist(),['old'])
 def test_already_announced_guidance_may_target_future_period(self):
  raw=pd.read_parquet(self.project/'f.parquet');raw.loc[0,'end_date']='20201231';raw.to_parquet(self.project/'f.parquet',index=False)
  z=self.store.guidance(as_of='2019-12-31');self.assertEqual(len(z),1);self.assertEqual(z.period_end.iloc[0],pd.Timestamp('2020-12-31'))
 def test_queries_outside_downloaded_coverage_do_not_silently_truncate(self):
  p=self.root/'latest.json';m=json.loads(p.read_text());m.update(first='2020-01-02',last='2020-01-06',fundamental_cutoff='2020-01-03');p.write_text(json.dumps(m))
  with self.assertRaises(ValueError):self.store.bars(end='2020-01-07')
  with self.assertRaises(ValueError):self.store.bars(start='2010-01-01')
  with self.assertRaises(ValueError):self.store.financials(as_of='2020-01-04')

if __name__=='__main__':unittest.main()
