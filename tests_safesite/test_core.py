import tempfile, unittest, random, csv, json
from pathlib import Path
from PIL import Image
from safesite_lab.data import groups,partition,prepare,rows,select_training,smoke_groups
from safesite_lab.metrics import iou,classification,detection
import numpy as np

class Core(unittest.TestCase):
    def test_hash_true_hamming_and_transitive(self):
        rec=[]
        for i,h in enumerate([0,3,15,2**60]):
            rec.append(dict(source="SHWD",image=f"{i}.jpg",sha256=str(i),pixel_hash=str(i),phash=f"{h:016x}",dhash=f"{h:016x}"))
        g,n=groups(rec,2)
        # 0 and 2**60 differ by one; 0↔3↔15 is transitive.
        self.assertEqual(len(g),1)
        self.assertGreaterEqual(n,3)
    def test_classifier_metrics(self):
        result=classification([0,1,0,1],[[.9,.1],[.1,.9],[.6,.4],[.2,.8]])
        self.assertEqual(result["macro_f1"],1.)
    def test_detector_ap(self):
        box=[1,1,10,10]
        gt={"a":[(0,box),(1,[20,20,30,30])]}
        p={"a":[(0,.9,box),(1,.8,[20,20,30,30])]}
        self.assertAlmostEqual(detection(gt,p)["map50_95"],1)
        self.assertEqual(detection(gt,{"a":[]})["map50"],0)
        self.assertAlmostEqual(iou(box,[box])[0],1)
    def test_prepare_end_to_end_tiny(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); base=root/"data/cleaned/SHWD/VOC2028"
            (base/"JPEGImages").mkdir(parents=True); (base/"Annotations").mkdir()
            inv=[]; rng=random.Random(41)
            for i in range(24):
                filename=f"{i:03}.jpg"; im=Image.new("RGB",(32,32),(i*8,i,50)); im.save(base/"JPEGImages"/filename)
                (base/"Annotations"/f"{i:03}.xml").write_text('<annotation><object><name>helmet</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>14</xmax><ymax>14</ymax></bndbox></object><object><name>no_helmet</name><bndbox><xmin>17</xmin><ymin>17</ymin><xmax>30</xmax><ymax>30</ymax></bndbox></object></annotation>')
                h=f"{rng.getrandbits(64):016x}"
                inv.append(dict(source="SHWD",image=filename,sha256=str(i),pixel_hash=str(i),phash=h,dhash=h))
            path=root/"results/cleaning/clean_manifest.csv"; path.parent.mkdir(parents=True)
            with path.open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(inv[0])); w.writeheader(); w.writerows(inv)
            s=prepare(root); self.assertEqual(s["images"],24); self.assertEqual(s["crops"],48)
            cr=rows(root/"data/safesite_v2/crops.csv"); tr=select_training(cr,3)
            self.assertEqual(len(tr),6); self.assertTrue(all(x["split"]=="train" for x in tr))
            a,b=smoke_groups(cr); self.assertFalse(a&b)
            self.assertTrue(all((root/r["path"]).is_file() for r in cr))
            self.assertTrue(s["zero_group_leakage"])
if __name__=="__main__": unittest.main()
