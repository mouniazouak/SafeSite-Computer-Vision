import unittest
from collections import Counter
from safesite_lab.error_analysis import audit_image

class AuditTests(unittest.TestCase):
    def test_single_match_and_duplicate(self):
        b=[0,0,10,10]
        tp,e=audit_image([(0,b)],[(0,.9,b),(0,.8,b)])
        self.assertEqual(tp,1); self.assertEqual([x["cause"] for x in e],["duplicate"])
    def test_confusion_and_missed(self):
        b=[0,0,10,10]
        tp,e=audit_image([(0,b),(1,[50,50,60,60])],[(1,.9,b)])
        self.assertEqual(tp,0)
        self.assertEqual(Counter(x["cause"] for x in e),Counter({"class_confusion":1,"overlap_without_tp":1,"missed":1}))
    def test_low_confidence(self):
        b=[0,0,10,10]
        tp,e=audit_image([(1,b)],[(1,.1,b)])
        self.assertEqual(tp,0); self.assertEqual([x["cause"] for x in e],["below_threshold"])
    def test_localization_and_background(self):
        b=[0,0,10,10]
        tp,e=audit_image([(0,b)],[(0,.9,[5,0,15,10]),(0,.8,[50,50,60,60])])
        self.assertEqual(tp,0)
        self.assertEqual(Counter(x["cause"] for x in e),Counter({"localization":1,"background":1,"overlap_without_tp":1}))
    def test_empty_gt(self):
        tp,e=audit_image([],[(1,.9,[0,0,10,10])])
        self.assertEqual(tp,0); self.assertEqual(e[0]["cause"],"background")

if __name__=="__main__": unittest.main()
