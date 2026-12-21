(ns holon.lattice.kernels-test
  (:require [augur.math :as m]
            [clojure.test :refer [deftest is testing]]
            [holon.lattice.kernels :as k]))

(defn- bits [^doubles a]
  (vec (map #(Double/doubleToLongBits (aget a %)) (range (alength a)))))

(defn- rand-arr [g n scale]
  (let [a (double-array n)]
    (dotimes [i n] (aset a i (* scale (m/next-double! g))))
    a))

(defn- copy [^doubles a] (java.util.Arrays/copyOf a (alength a)))

(deftest draw-samples-match-pure-bit-exact
  (doseq [[mode lam phi q mean-p shape scale]
          [[0 2.0 2.5 1.0 0.0 0.0 0.0]
           [0 0.0 3.0 1.0 0.0 0.0 0.0]
           [1 2.0 0.5 1.0 0.0 0.0 0.0]
           [1 0.0 0.8 1.0 0.0 0.0 0.0]
           [2 1.5 0.4 0.7 0.0 2.5 0.8]
           [2 0.0 0.4 0.7 0.0 2.5 0.8]
           [3 1.5 0.4 0.7 2.4 0.0 0.0]
           [3 0.0 0.4 0.7 2.4 0.0 0.0]]]
    (let [g1 (m/rng 7) g2 (m/rng 7)
          a (double-array 64) b (double-array 64)]
      (k/draw-samples-pure! g1 a 64 mode lam phi q mean-p shape scale)
      (k/draw-samples! g2 b 64 mode lam phi q mean-p shape scale)
      (is (= (vec (map #(Double/doubleToLongBits %) a))
             (vec (map #(Double/doubleToLongBits %) b)))
          (str "draw mode " mode))
      (is (= (vec g1) (vec g2))))))

(deftest draw-step-fast-matches-pure-bit-exact
  (doseq [calib? [true false]]
    (let [g (m/rng 123)
          C 3 K 5 n 5
          ratesflat (rand-arr g (* n C) 4.0)
          dispflat (let [a (rand-arr g (* n C) 3.0)]
                     (dotimes [i (* n C)] (aset a i (+ 0.2 (aget a i)))) a)
          fracflat (let [a (double-array (* n C))]
                     (dotimes [i (* n C)] (aset a i (if (even? i) 0.0 1.0))) a)
          calscale (let [a (rand-arr g (* n C) 1.0)] (dotimes [i (* n C)] (aset a i (+ 0.5 (aget a i)))) a)
          calnflat (rand-arr g (* n C K 10.0) 2.0)
          calposflat (rand-arr g (* n C K 10.0) 1.5)
          edges (double-array [0.02 0.05 0.1 0.15 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 0.95 1.0])
          K2 14
          ;; use K=14 arrays matching edges length
          calnflat (rand-arr g (* n C K2) 3.0)
          calposflat (rand-arr g (* n C K2) 2.0)
          ip (long-array [C K2 n 1])
          dpar (double-array [1.0 0.05 100.0])
          order (long-array [0 2 1 4 3])
          y1 (double-array (* n C)) y2 (double-array (* n C))
          g1 (m/rng 55) g2 (m/rng 55)
          sy1 (double-array K2) sw1 (double-array K2) st1 (long-array K2)
          sy2 (double-array K2) sw2 (double-array K2) st2 (long-array K2)]
      (aset ip 3 (if calib? 1 0))
      (k/draw-step-fast-pure! g1 ratesflat y1 order n ip dpar dispflat fracflat
                              calnflat calposflat calscale edges sy1 sw1 st1)
      (k/draw-step-fast! g2 ratesflat y2 order n ip dpar dispflat fracflat
                         calnflat calposflat calscale edges sy2 sw2 st2)
      (is (= (vec (map #(Double/doubleToLongBits %) y1))
             (vec (map #(Double/doubleToLongBits %) y2)))
          (str "draw-step-fast calib " calib?))
      (is (= (vec g1) (vec g2))))))

(deftest history-and-output-batches-match-pure-bit-exact
  (let [g (m/rng 12)
        C 2 S 2 sc (* S C) n 3
        h1 (rand-arr g (* n sc) 3.0) h2 (copy h1)
        y (rand-arr g (* n C) 4.0)
        order (long-array [0 2 1])
        ip (long-array [S C sc])
        decays (double-array [0.5 0.9])]
    (k/history-step-batch-pure! h1 y order 3 ip decays)
    (k/history-step-batch! h2 y order 3 ip decays)
    (is (= (bits h1) (bits h2))))
  (let [g (m/rng 13)
        y (rand-arr g 12 2.0)
        t1 (double-array 16) t2 (double-array 16)
        outids (long-array [2 0])
        slots (long-array [0 1])]
    (k/accumulate-totals-pure! y t1 outids slots 2 3 2 4)
    (k/accumulate-totals! y t2 outids slots 2 3 2 4)
    (is (= (bits t1) (bits t2)))))

(deftest rate-step-pre-matches-rate-step-batch-bit-exact
  (let [g (m/rng 19)
        nn 5 C 2 sc 4 k 3 norder 4
        rates1 (rand-arr g (* nn C) 3.0)
        rates2 (copy rates1)
        muf (double-array (* nn C))
        kp (double-array (* nn C))
        lof (double-array (* nn C))
        lcf (double-array (* nn C))
        alphaflat (double-array (* nn C k sc))
        srcflat (long-array (* nn k))
        srcoff (long-array (for [ii (range nn)] (* ii k)))
        srccnt (long-array (repeat nn k))
        chflat (long-array [1 2 3 0 0])
        chwflat (double-array [0.5 0.75 1.0 0.25 0.5])
        chcnt (long-array [2 1 0 1 0])
        choff (long-array [0 2 3 3 4])
        simhf (rand-arr g (* nn sc) 3.0)
        ybarflat (rand-arr g (* nn C) 3.0)
        order (long-array [1 2 0 3])
        alphaoff (long-array (for [ii (range nn)] (* ii C k sc)))
        ip (long-array [C sc norder])
        ip2 ip
        dpar (double-array [20.0 0.95])]
    (dotimes [ii nn]
      (let [b (* ii C)]
        (System/arraycopy (rand-arr g C 3.0) 0 muf b C)
        (System/arraycopy (rand-arr g C 1.0) 0 kp b C)
        (System/arraycopy (rand-arr g C 1.0) 0 lof b C)
        (System/arraycopy (rand-arr g C 1.0) 0 lcf b C)
        (let [^doubles a (rand-arr g (* C k sc) 2.0)]
          (System/arraycopy a 0 alphaflat (* ii C k sc) (alength a)))
        (dotimes [j k] (aset srcflat (+ (* ii k) j) (long (mod (+ ii j 1) nn))))))
    ;; rate-step-batch reference on rates1 (ip with 3 elements)
    (k/rate-step-batch-pure! rates1 simhf ybarflat muf kp lof lcf alphaflat
                              alphaoff srcflat srcoff srccnt chflat choff chcnt
                              order ip dpar)
    ;; precompute pure vs native
    (let [me1 (double-array (* nn C)) gc1 (double-array (* nn C))
          w1 (double-array (* nn C)) om1 (double-array (* nn C))
          ea1 (double-array (* nn C k sc))
          me2 (double-array (* nn C)) gc2 (double-array (* nn C))
          w2 (double-array (* nn C)) om2 (double-array (* nn C))
          ea2 (double-array (* nn C k sc))]
      (k/rate-step-precompute-pure! ybarflat muf lof lcf alphaflat alphaoff
                                    srcflat srcoff srccnt order norder ip dpar
                                    me1 gc1 w1 om1 ea1)
      (k/rate-step-precompute! ybarflat muf lof lcf alphaflat alphaoff
                               srcflat srcoff srccnt order norder ip dpar
                               me2 gc2 w2 om2 ea2)
      (is (= (bits me1) (bits me2)) "mueff")
      (is (= (bits gc1) (bits gc2)) "gcap")
      (is (= (bits w1) (bits w2)) "widx")
      (is (= (bits om1) (bits om2)) "omw")
      (is (= (bits ea1) (bits ea2)) "effalpha")
      (let [chwones (double-array [1.0 1.0 1.0 1.0 1.0])
            rates3 (copy rates2)]
        (k/rate-step-pre-pure! rates2 simhf me1 gc1 kp w1 om1 ea1 alphaoff
                               srcflat srcoff srccnt chflat chwones choff chcnt order ip2)
        (is (= (bits rates1) (bits rates2)) "rate-step-pre unweighted matches batch")
        (k/rate-step-pre! rates3 simhf me2 gc2 kp w2 om2 ea2 alphaoff
                          srcflat srcoff srccnt chflat chwones choff chcnt order ip2)
        (is (= (bits rates2) (bits rates3)) "rate-step-pre native unweighted"))
      (let [wp (copy rates2) wn (copy rates2)]
        (k/rate-step-pre-pure! wp simhf me1 gc1 kp w1 om1 ea1 alphaoff
                               srcflat srcoff srccnt chflat chwflat choff chcnt order ip2)
        (k/rate-step-pre! wn simhf me2 gc2 kp w2 om2 ea2 alphaoff
                          srcflat srcoff srccnt chflat chwflat choff chcnt order ip2)
        (is (= (bits wp) (bits wn)) "rate-step-pre weighted native matches pure")
        (is (not= (bits wp) (bits rates2)) "weights change projected child sums")))))

(deftest hist-bounds-match-pure-bit-exact
  (let [g (m/rng 77)
        nb 64
        hist (rand-arr g nb 5.0)]
    (doseq [[scale total] [[1.0 100.0] [0.5 3.0] [1.2 0.0]]]
      (let [o1 (double-array 2) o2 (double-array 2)]
        (k/hist-bounds-pure! hist 0 scale total nb -12.0 4.0 0.1 0.9 o1)
        (k/hist-bounds! hist 0 scale total nb -12.0 4.0 0.1 0.9 o2)
        (is (= (bits o1) (bits o2)))))))

(deftest calibrated-p-native-matches-pure-bit-exact
  (let [g (m/rng 41)
        K 12
        edges (double-array [0.02 0.05 0.1 0.15 0.2 0.3 0.4 0.5 0.65 0.8 0.92 1.0])
        caln (rand-arr g K 5.0)
        calpos (rand-arr g K 3.0)
        scale 0.8]
    (doseq [raw-p [0.0 0.03 0.12 0.25 0.55 0.97 1.0]]
      (let [sy1 (double-array K) sw1 (double-array K) st1 (long-array K)
            sy2 (double-array K) sw2 (double-array K) st2 (long-array K)
            a (k/calibrated-p-pure caln calpos scale 0 edges 1.0 K raw-p sy1 sw1 st1)
            b (k/calibrated-p! caln calpos scale 0 edges 1.0 K raw-p sy2 sw2 st2)]
        (is (= (Double/doubleToLongBits a) (Double/doubleToLongBits b)))
        (is (= (bits sy1) (bits sy2)))
        (is (= (vec sw1) (vec sw2)))))))

(deftest predict-issued-node-matches-composed-kernels-bit-exact
  (let [g (m/rng 91)
        C 3 sc 6 k 3 nn 4
        ch (long-array [1 2])
        src (long-array [0 1 3])
        chw (double-array [0.5 0.75])]
    (doseq [nch [0 2] idx [1 3]]
      (let [base {:lamown (rand-arr g C 2.0) :lam (rand-arr g C 2.0)
                  :lamch (rand-arr g C 2.0) :chsum (rand-arr g C 2.0)
                  :calibpred (rand-arr g C 2.0) :mu (rand-arr g C 2.0)
                  :alpha (rand-arr g (* C k sc) 1.0)
                  :ybar (doto (rand-arr g C 2.0) (aset 0 1.0))
                  :kappa (rand-arr g C 1.0) :lo (rand-arr g C 1.0)
                  :lc (rand-arr g C 1.0)}
            mk (fn [] (into {} (map (fn [[k v]] [k (copy v)]) base)))
            hflat (rand-arr g (* nn sc) 2.0)
            ybarflat (rand-arr g (* nn C) 2.0)
            lamflat0 (rand-arr g (* nn C) 2.0)
            lamflat1 (copy lamflat0)
            lamflat2 (copy lamflat0)
            calibflat0 (rand-arr g (* nn C) 2.0)
            calibflat1 (copy calibflat0)
            calibflat2 (copy calibflat0)
            a (mk) b (mk)
            ip (long-array [k C sc nch idx])
            dp (double-array [20.0 0.95])]
        (k/own-rate-pure! (:lamown a) (:mu a) (:alpha a) hflat src k C sc)
        (k/blend-pure! (:lam a) (:lamch a) (:chsum a) (:lamown a) (:kappa a)
                       (:lo a) (:lc a) (:ybar a) lamflat1 ch chw nch idx C 20.0)
        (k/fill-issued-pure! (:calibpred a) (:mu a) (:alpha a) (:ybar a)
                             (:kappa a) (:lo a) (:lc a) hflat ybarflat calibflat1
                             src ch chw nch idx k C sc (double-array [20.0 0.95]))
        (k/predict-issued-node-pure!
         (:lamown b) (:lam b) (:lamch b) (:chsum b) (:calibpred b)
         (:mu b) (:alpha b) (:ybar b) (:kappa b) (:lo b) (:lc b)
         hflat ybarflat lamflat2 calibflat2 src ch chw ip dp)
        (doseq [k2 [:lamown :lam :lamch :chsum :calibpred]]
          (is (= (bits (get a k2)) (bits (get b k2))) (str "pure " k2)))
        (is (= (bits lamflat1) (bits lamflat2)))
        (is (= (bits calibflat1) (bits calibflat2)))
        ;; native
        (let [c (mk)
              lamflat3 (copy lamflat0)
              calibflat3 (copy calibflat0)]
          (k/predict-issued-node!
           (:lamown c) (:lam c) (:lamch c) (:chsum c) (:calibpred c)
           (:mu c) (:alpha c) (:ybar c) (:kappa c) (:lo c) (:lc c)
           hflat ybarflat lamflat3 calibflat3 src ch chw ip dp)
          (doseq [k2 [:lamown :lam :lamch :chsum :calibpred]]
            (is (= (bits (get b k2)) (bits (get c k2))) (str "native " k2)))
          (is (= (bits lamflat2) (bits lamflat3)))
          (is (= (bits calibflat2) (bits calibflat3))))))))

(deftest calib-disp-node-matches-pure-bit-exact
  (doseq [calib? [true false]]
    (let [g (m/rng 101)
          C 3 K 12
          y (rand-arr g C 4.0)
          lam (doto (rand-arr g C 3.0) (aset 1 0.0))
          disp0 (doto (rand-arr g C 2.0) (aset 0 0.5))
          disp1 (copy disp0)
          frac (double-array [1.0 0.0 1.0])
          caln0 (rand-arr g (* C K) 4.0) caln1 (copy caln0)
          calpos0 (rand-arr g (* C K) 2.0) calpos1 (copy calpos0)
          calscale0 (double-array [0.8 1.0 0.0]) calscale1 (copy calscale0)
          edges (double-array [0.02 0.05 0.1 0.15 0.2 0.3 0.4 0.5 0.65 0.8 0.92 1.0])
          obsc (rand-arr g C 50.0)
          ip (long-array [C K (if calib? 1 0)])
          dp (double-array [0.999 0.05 100.0 0.2 0.005])]
      (k/calib-disp-node-pure! y lam disp0 frac caln0 calpos0 calscale0
                               edges obsc ip dp)
      (k/calib-disp-node! y lam disp1 frac caln1 calpos1 calscale1
                          edges obsc ip dp)
      (is (= (bits disp0) (bits disp1)) (str "disp " calib?))
      (is (= (bits caln0) (bits caln1)) (str "caln " calib?))
      (is (= (bits calpos0) (bits calpos1)) (str "calpos " calib?))
      (is (= (bits calscale0) (bits calscale1)) (str "scale " calib?)))))

(deftest calib-disp-zero-prediction-fallback-unit-invariant
  (let [C 1 K 12
        edges (double-array [0.02 0.05 0.1 0.15 0.2 0.3
                             0.4 0.5 0.65 0.8 0.92 1.0])
        rel-disp (fn [f u]
                   (let [y (double-array [1.0])
                         lam (double-array [0.0])
                         disp (double-array [u])
                         frac (double-array [1.0])
                         caln (double-array K)
                         calpos (double-array K)
                         calscale (double-array [1.0])
                         obsc (double-array [0.0])
                         ip (long-array [C K 1])
                         dp (double-array [0.999 0.05 100.0 0.2 0.005 u])]
                     (f y lam disp frac caln calpos calscale edges obsc ip dp)
                     (/ (aget disp 0) u)))]
    (doseq [[label f] [["pure" k/calib-disp-node-pure!]
                       ["native" k/calib-disp-node!]]]
      (let [r1 (rel-disp f 1.0)
            r3 (rel-disp f 3.0)]
        (is (< (Math/abs (- r1 10.9)) 1e-9) (str label " unit 1 expected 10.9"))
        (is (< (Math/abs (- r3 r1)) 1e-12)
            (str label " fallback mismatch unit 3 vs unit 1: " r3 " vs " r1))))))

(deftest rng-samplers-match-augur-bit-exact
  (let [g1 (m/rng 123456)
        g2 (m/rng 123456)]
    (dotimes [_ 2000]
      (is (= (Double/doubleToLongBits (m/next-double! g1))
             (Double/doubleToLongBits (k/rng-next-pure! g2)))))
    (is (= (vec g1) (vec g2))))
  (let [g1 (m/rng 99) g2 (m/rng 99)]
    (dotimes [_ 500]
      (is (= (Double/doubleToLongBits (m/normal! g1))
             (Double/doubleToLongBits (k/rng-normal-pure! g2))))))
  (doseq [shape [0.5 1.3 4.0] scale [0.7 2.0]]
    (let [g1 (m/rng 17) g2 (m/rng 17)]
      (dotimes [_ 100]
        (is (= (Double/doubleToLongBits (m/gamma! g1 shape scale))
               (Double/doubleToLongBits (k/rng-gamma-pure! g2 shape scale)))))))
  (doseq [lam [0.0 0.7 5.0 51.0 120.0]]
    (let [g1 (m/rng 23) g2 (m/rng 23)]
      (dotimes [_ 100]
        (is (= (m/poisson! g1 lam) (k/rng-poisson-pure! g2 lam))))))
  (doseq [phi [0.5 1.0 2.5] mean [0.0 1.0 4.0]]
    (let [g1 (m/rng 31) g2 (m/rng 31)]
      (dotimes [_ 100]
        (is (= (Double/doubleToLongBits (m/neg-binomial! g1 mean phi))
               (Double/doubleToLongBits (k/rng-neg-binomial-pure! g2 mean phi))))))))

(defn- learn-args
  "Fresh argument arrays for one learn-pure!/learn-node! call."
  [k C sc hflat rs y own0]
  (let [copies (fn [^doubles a] (java.util.Arrays/copyOf a (alength a)))
        alpha (doto (double-array (* C k sc)) (aset 0 0.7) (aset 5 0.4))
        sa (double-array (map #(+ 0.1 (* 0.03 %))
                               (range (* C k sc))))
        ta (double-array (map #(+ 0.2 (* 0.05 %))
                               (range (* C k sc))))]
    {:y y :own own0 :r (double-array C)
     :alpha (copies alpha) :sa1 (copies sa) :sa2 (copies sa)
     :ta1 (copies ta) :ta2 (copies ta)
     :obs1 (double-array C) :obs2 (double-array C)
     :frac1 (double-array C) :frac2 (double-array C)
     :rho1 (double-array C) :rho2 (double-array C)
     :level1 (double-array C) :level2 (double-array C)
     :mu (double-array (range 1.0 (inc C)))
     :smu (double-array C) :tmu (double-array C)
     :ybar (double-array C) :rs rs :hflat hflat
     :src (long-array [0])
     :ip (long-array [k C sc])
     :dp (double-array [0.9 0.96 0.5 0.3])}))

(deftest learn-decays-sa-on-zero-activity-and-ta-per-channel
  (let [k 1 C 2 sc 4
        hflat (double-array sc)
        rs (double-array C)
        y (double-array C)
        own (double-array [2.0 2.0])
        a (learn-args k C sc hflat rs y own)
        rho0 0.9]
    (k/learn-pure! y own (:r a) (:alpha a) (:sa1 a) (:ta1 a)
                   (:obs1 a) (:frac1 a) (:rho1 a) (:level1 a)
                   (:mu a) (:smu a) (:tmu a) (:ybar a) rs hflat (:src a)
                   (:ip a) (:dp a))
    (testing "zero-activity source still decays both sa and ta"
      (dotimes [c C]
        (dotimes [jq (* k sc)]
          (let [i (+ (* c (* k sc)) jq)
                sa-old (+ 0.1 (* 0.03 i))
                ta-old (+ 0.2 (* 0.05 i))]
            (is (< (Math/abs (- (aget ^doubles (:sa1 a) i) (* rho0 sa-old))) 1e-12)
                (str "sa " i))
            (is (< (Math/abs (- (aget ^doubles (:ta1 a) i) (* rho0 ta-old))) 1e-12)
                (str "ta " i))))))
    (testing "alarmed channel uses its own rho-c for both sa and ta"
      (let [rs (double-array [0.0 1.0])
            hflat (double-array [0.0 2.0 0.0 1.0])
            y (double-array [3.25 1.0])
            own (double-array [2.0 3.0])
            b1 (learn-args k C sc hflat rs y own)
            b2 (learn-args k C sc hflat rs y own)]
        (k/learn-pure! y own (:r b1) (:alpha b1) (:sa1 b1) (:ta1 b1)
                       (:obs1 b1) (:frac1 b1) (:rho1 b1) (:level1 b1)
                       (:mu b1) (:smu b1) (:tmu b1) (:ybar b1) rs hflat
                       (:src b1) (:ip b1) (:dp b1))
        (k/learn-node! y own (:r b2) (:alpha b2) (:sa2 b2) (:ta2 b2)
                       (:obs2 b2) (:frac2 b2) (:rho2 b2) (:level2 b2)
                       (:mu b2) (:smu b2) (:tmu b2) (:ybar b2) rs hflat
                       (:src b2) (:ip b2) (:dp b2))
        (let [rcs (aget ^doubles (:rho1 b1) 1)]
          (is (< (Math/abs (- rcs 0.5)) 1e-12) "alarmed channel rho-c")
          (dotimes [c C]
            (let [rc (aget ^doubles (:rho1 b1) c)
                  rc-alarm 0.5
                  rc-exp (if (= c 1) rc-alarm rc)]
              (is (< (Math/abs (- rc rc-exp)) 1e-12))
              (dotimes [q sc]
                (let [i (+ (* c (* k sc)) q)
                      hq (aget hflat q)
                      sa-old (+ 0.1 (* 0.03 i))
                      ta-old (+ 0.2 (* 0.05 i))
                      r (/ (aget y c) (aget own c))
                      alpha (aget ^doubles (:alpha b1) i)
                      sa-exp (if (not= hq 0.0)
                               (+ (* rc sa-old) (* (* r alpha) hq))
                               (* rc sa-old))
                      ta-exp (+ (* rc ta-old) hq)]
                  (is (< (Math/abs (- (aget ^doubles (:sa1 b1) i) sa-exp)) 1e-12)
                      (str "alarmed sa c" c " q" q))
                  (is (< (Math/abs (- (aget ^doubles (:ta1 b1) i) ta-exp)) 1e-12)
                      (str "alarmed ta c" c " q" q)))))))
        (doseq [[label a1 a2] [["r" (:r b1) (:r b2)]
                               ["sa" (:sa1 b1) (:sa2 b2)]
                               ["ta" (:ta1 b1) (:ta2 b2)]
                               ["obs" (:obs1 b1) (:obs2 b2)]
                               ["frac" (:frac1 b1) (:frac2 b2)]
                               ["rho" (:rho1 b1) (:rho2 b2)]
                               ["level" (:level1 b1) (:level2 b2)]
                               ["smu" (:smu b1) (:smu b2)]
                               ["tmu" (:tmu b1) (:tmu b2)]
                               ["ybar" (:ybar b1) (:ybar b2)]]]
          (is (= (bits a1) (bits a2)) (str "learn parity " label)))))))

(deftest native-kernels-match-pure-bit-exact
  (let [g (m/rng 77)
        C 6 sc 12 k 5
        cl (fn [^doubles a] (java.util.Arrays/copyOf a (alength a)))]
    (letfn [(pair-arrays [xs]
              (let [mk #(doall (map cl xs))]
                [(mk) (mk)]))]
      ;; own-rate
      (let [mu (rand-arr g C 3.0)
            alpha (rand-arr g (* C k sc) 0.2)
            hflat (rand-arr g (* 6 sc) 4.0)
            src (long-array [0 1 2 3 4 0 1])
            a (double-array C) b (double-array C)]
        (k/own-rate-pure! a mu alpha hflat src k C sc)
        (k/own-rate! b mu alpha hflat src k C sc)
        (is (= (bits a) (bits b)) "own-rate"))
      ;; blend leaf and parent
      (doseq [[nch ch] [[0 (long-array 0)] [2 (long-array [0 1])]]]
        (let [chw (if (pos? nch) (double-array [0.5 0.75]) (double-array 0))
              [lam1 lam2] (pair-arrays [(rand-arr g C 0.0)])
              [lamch1 lamch2] (pair-arrays [(rand-arr g C 2.0)])
              [chs1 chs2] (pair-arrays [(rand-arr g C 1.0)])
              [own1 own2] (pair-arrays [(rand-arr g C 2.0)])
              [kp1 kp2] (pair-arrays [(rand-arr g C 1.0)])
              [lo1 lo2] (pair-arrays [(rand-arr g C 1.0)])
              [lc1 lc2] (pair-arrays [(rand-arr g C 1.0)])
              [yb1 yb2] (pair-arrays [(rand-arr g C 2.0)])
              [lf1 lf2] (pair-arrays [(rand-arr g (* 4 C) 3.0)])]
          (k/blend-pure! (first lam1) (first lamch1) (first chs1) (first own1)
                         (first kp1) (first lo1) (first lc1) (first yb1) (first lf1)
                         ch chw nch 2 C 20.0)
          (k/blend! (first lam2) (first lamch2) (first chs2) (first own2)
                    (first kp2) (first lo2) (first lc2) (first yb2) (first lf2)
                    ch chw nch 2 C 20.0)
          (is (= (bits (first lam1)) (bits (first lam2))) (str "blend lam nch " nch))
          (is (= (bits (first lamch1)) (bits (first lamch2))))
          (is (= (bits (first chs1)) (bits (first chs2))))
          (is (= (bits (first lf1)) (bits (first lf2))))))
      ;; fill-issued
      (doseq [[nch ch] [[0 (long-array 0)] [2 (long-array [0 1])]]]
        (let [chw (if (pos? nch) (double-array [0.5 0.75]) (double-array 0))
              [o1 o2] (pair-arrays [(double-array C)])
              mu (rand-arr g C 3.0)
              alpha (rand-arr g (* C k sc) 2.0)
              ybar (rand-arr g C 3.0)
              kappa (rand-arr g C 1.0)
              lo (rand-arr g C 1.0)
              lc (rand-arr g C 1.0)
              hflat (rand-arr g (* 6 sc) 4.0)
              ybarflat (rand-arr g (* 6 C) 3.0)
              [cf1 cf2] (pair-arrays [(rand-arr g (* 4 C) 2.0)])
              src (long-array [0 1 2 3 4 0])]
          (let [dpar (double-array [20.0 0.95])]
            (k/fill-issued-pure! (first o1) mu alpha ybar kappa lo lc hflat ybarflat
                                 (first cf1) src ch chw nch 2 k C sc dpar)
            (k/fill-issued! (first o2) mu alpha ybar kappa lo lc hflat ybarflat
                            (first cf2) src ch chw nch 2 k C sc dpar))
          (is (= (bits (first o1)) (bits (first o2))) (str "fill-issued out nch " nch))
          (is (= (bits (first cf1)) (bits (first cf2))))))
      ;; refresh
      (let [[mu1 mu2] (pair-arrays [(rand-arr g C 1.0)])
            [al1 al2] (pair-arrays [(rand-arr g (* C k sc) 1.0)])
            [sm1 sm2] (pair-arrays [(rand-arr g C 2.0)])
            [tm1 tm2] (pair-arrays [(rand-arr g C 2.0)])
            [h1 h2] (pair-arrays [(rand-arr g sc 3.0)])
            [ms1 ms2] (pair-arrays [(rand-arr g C 0.8)])
            [sa1 sa2] (pair-arrays [(rand-arr g (* C k sc) 2.0)])
            [ta1 ta2] (pair-arrays [(rand-arr g (* C k sc) 2.0)])
            [pr1 pr2] (pair-arrays [(rand-arr g (* C k sc) 1.0)])
            [yb1 yb2] (pair-arrays [(rand-arr g C 3.0)])
            [ybf1 ybf2] (pair-arrays [(rand-arr g (* 6 C) 3.0)])
            src (long-array [0 1 2 3 4 0])]
        (k/refresh-pure! (first mu1) (first al1) (first sm1) (first tm1)
                         (first h1) (first ms1) (first sa1) (first ta1)
                         (first pr1) (first yb1) (first ybf1) src k C sc 0.5 1.0)
        (k/refresh-node! (first mu2) (first al2) (first sm2) (first tm2)
                         (first h2) (first ms2) (first sa2) (first ta2)
                         (first pr2) (first yb2) (first ybf2) src k C sc 0.5 1.0)
        (is (= (bits (first mu1)) (bits (first mu2))) "refresh mu")
        (is (= (bits (first al1)) (bits (first al2))) "refresh alpha")
        (is (= (bits (first ybf1)) (bits (first ybf2)))))
      ;; sort idxs by rank
      (let [a (long-array [4 2 5 0 3 1])
            b (long-array [4 2 5 0 3 1])
            rank (long-array [2 5 1 3 0 4])]
        (k/sort-idxs-by-rank-pure! a 6 rank)
        (k/sort-idxs-by-rank! b 6 rank)
        (is (= (vec a) (vec b)))
        (is (= [4 2 0 3 5 1] (vec a))))
      ;; rate-node (predict-rates/sim projected rate)
      (let [[rf1 rf2] (pair-arrays [(rand-arr g (* 4 C) 3.0)])
            hflat (rand-arr g (* 6 sc) 4.0)
            ybarflat (rand-arr g (* 6 C) 3.0)
            alpha (rand-arr g (* C k sc) 2.0)
            mu (rand-arr g C 3.0)
            ybar (rand-arr g C 3.0)
            kappa (rand-arr g C 1.0)
            lo (rand-arr g C 1.0)
            lc (rand-arr g C 1.0)
            src (long-array [0 1 2 3 4 0])
            ch (long-array [0 1])
            chw (double-array [0.5 0.75])]
        (k/rate-node-pure! (first rf1) hflat ybarflat alpha mu ybar kappa lo lc
                           src ch chw 2 2 k C sc (double-array [20.0 0.95]))
        (k/rate-node! (first rf2) hflat ybarflat alpha mu ybar kappa lo lc
                      src ch chw 2 2 k C sc (double-array [20.0 0.95]))
        (is (= (bits (first rf1)) (bits (first rf2))) "rate-node"))
      ;; batched projected rates pure vs native
      (let [nn 4 C 2 sc 4 k 3
            rates1 (rand-arr g (* nn C) 3.0)
            rates2 (copy rates1)
            muf (double-array (* nn C))
            kp (double-array (* nn C))
            lof (double-array (* nn C))
            lcf (double-array (* nn C))
            alphaflat (rand-arr g (* nn C k sc) 2.0)
            srcflat (long-array [0 1 2 1 2 3 2 3 0 3 0 1])
            srcoff (long-array [0 3 6 9])
            srccnt (long-array [3 3 3 3])
            chflat (long-array [1 2])
            chcnt (long-array [2 0 0 0])
            choff (long-array [0 2 2 2])
            simhf (rand-arr g (* nn sc) 3.0)
            ybarflat (rand-arr g (* nn C) 3.0)
            alphaoff (long-array [0 (* C k sc) (* 2 C k sc) (* 3 C k sc)])
            order (long-array [1 2 0])
            ip (long-array [C sc 3 0])
            dpar (double-array [20.0 0.95])]
        (dotimes [ii nn]
          (let [b (* ii C)]
            (System/arraycopy (rand-arr g C 3.0) 0 muf b C)
            (System/arraycopy (rand-arr g C 1.0) 0 kp b C)
            (System/arraycopy (rand-arr g C 1.0) 0 lof b C)
            (System/arraycopy (rand-arr g C 1.0) 0 lcf b C)))
        (k/rate-step-batch-pure! rates1 simhf ybarflat muf kp lof lcf alphaflat
                                  alphaoff srcflat srcoff srccnt chflat choff chcnt
                                  order ip dpar)
        (k/rate-step-batch! rates2 simhf ybarflat muf kp lof lcf alphaflat
                            alphaoff srcflat srcoff srccnt chflat choff chcnt
                            order ip dpar)
        (is (= (bits rates1) (bits rates2)) "rate-step-batch"))
      ;; cusum
      (let [[y1 y2] (pair-arrays [(rand-arr g C 5.0)])
            lam (rand-arr g C 5.0)
            mk (fn [] [(double-array C) (double-array C) (double-array C)
                       (long-array C) (rand-arr g C 8.0) (rand-arr g C 2.0)])
            [sp1 sn1 st1 fl1 ob1 dp1] (mk)
            [sp2 sn2 st2 fl2 ob2 dp2] (mk)
            ip (long-array [C 42 10])
            dp (double-array [0.5 2.0 1.0])]
        (dotimes [i C] (aset fl1 i -1) (aset fl2 i -1))
        (k/update-cusum-pure! (first y1) lam sp1 sn1 st1 fl1 ob1 dp1 ip dp)
        (k/update-cusum! (first y2) lam sp2 sn2 st2 fl2 ob2 dp2 ip dp)
        (is (= (bits sp1) (bits sp2)) "cusum sp")
        (is (= (bits sn1) (bits sn2)) "cusum sn")
        (is (= (bits st1) (bits st2)) "cusum strength")
        (is (= (vec fl1) (vec fl2)) "cusum flags"))
      ;; learn (integer + fractional, regime strength)
      (let [y0 (doto (rand-arr g C 5.0) (aset 2 3.25) (aset 4 1.0))
            y1 (copy y0) y2 (copy y0)
            [ow1 ow2] (pair-arrays [(rand-arr g C 3.0)])
            [al1 al2] (pair-arrays [(rand-arr g (* C k sc) 1.0)])
            [sa1 sa2] (pair-arrays [(rand-arr g (* C k sc) 2.0)])
            [ta1 ta2] (pair-arrays [(rand-arr g (* C k sc) 2.0)])
            [ob1 ob2] (pair-arrays [(rand-arr g C 5.0)])
            [rs1 rs2] (pair-arrays [(rand-arr g C 0.7)])
            mu (rand-arr g C 2.0)
            smu (rand-arr g C 2.0)
            tmu (rand-arr g C 2.0)
            yb (rand-arr g C 3.0)
            hf (rand-arr g (* 6 sc) 4.0)
            src (long-array [0 1 2 3 4 0])
            [r1 r2] [(double-array C) (double-array C)]
            [fr1 fr2] [(double-array C) (double-array C)]
            [rc1 rc2] [(double-array C) (double-array C)]
            [lc1 lc2] [(double-array C) (double-array C)]
            ip (long-array [k C sc])
            dp (double-array [0.98 0.96 0.99 0.3])]
        (k/learn-pure! y1 (first ow1) r1 (first al1) (first sa1) (first ta1)
                       (first ob1) fr1 rc1 lc1 mu smu tmu yb (first rs1) hf src ip dp)
        (k/learn-node! y2 (first ow2) r2 (first al2) (first sa2) (first ta2)
                       (first ob2) fr2 rc2 lc2 mu smu tmu yb (first rs2) hf src ip dp)
        (doseq [[label a b] [["r" r1 r2] ["sa" (first sa1) (first sa2)]
                             ["ta" (first ta1) (first ta2)] ["obs" (first ob1) (first ob2)]
                             ["frac" fr1 fr2] ["rho" rc1 rc2] ["level" lc1 lc2]]]
          (is (= (bits a) (bits b)) (str "learn " label)))))))

(deftest calib-table-node-native-matches-pure-and-preserves-disp
  (doseq [calib? [true false]]
    (let [g (m/rng 107)
          C 3 K 12
          y (rand-arr g C 4.0)
          lam (doto (rand-arr g C 3.0) (aset 1 0.0))
          disp0 (doto (rand-arr g C 2.0) (aset 0 0.5))
          frac (double-array [1.0 0.0 1.0])
          caln0 (rand-arr g (* C K) 4.0)
          calpos0 (rand-arr g (* C K) 2.0)
          calscale0 (double-array [0.8 1.0 0.0])
          edges (double-array [0.02 0.05 0.1 0.15 0.2 0.3 0.4 0.5 0.65 0.8 0.92 1.0])
          obsc (rand-arr g C 50.0)
          ip (long-array [C K (if calib? 1 0)])
          dp (double-array [0.999 0.05 100.0 0.2 0.005 1.0])
          disp-p (copy disp0) disp-n (copy disp0) disp-ref (copy disp0)
          caln-p (copy caln0) calpos-p (copy calpos0) calscale-p (copy calscale0)
          caln-n (copy caln0) calpos-n (copy calpos0) calscale-n (copy calscale0)
          caln-r (copy caln0) calpos-r (copy calpos0) calscale-r (copy calscale0)]
      (k/calib-table-node-pure! y lam disp-p frac caln-p calpos-p calscale-p
                                edges ip dp)
      (k/calib-table-node! y lam disp-n frac caln-n calpos-n calscale-n
                           edges ip dp)
      (k/calib-disp-node-pure! y lam disp-ref frac caln-r calpos-r calscale-r
                               edges obsc ip dp)
      (is (= (bits disp-p) (bits disp0)) (str "pure leaves disp untouched " calib?))
      (is (= (bits disp-n) (bits disp0)) (str "native leaves disp untouched " calib?))
      (doseq [[label a b] [["caln pure/native" caln-p caln-n]
                           ["calpos pure/native" calpos-p calpos-n]
                           ["calscale pure/native" calscale-p calscale-n]
                           ["caln matches calib-disp" caln-p caln-r]
                           ["calpos matches calib-disp" calpos-p calpos-r]
                           ["calscale matches calib-disp" calscale-p calscale-r]]]
        (is (= (bits a) (bits b)) (str label " calib=" calib?))))))

(defn- run-pnb-chunk-pair
  [uncertain? has-shocks? calib? paths? horizon]
  (let [C 2 sc 4 S 2 norder 3 K 4 sims 8 from 0 to 8
        nslots (* C norder)
        total-src 5 total-ch 2
        total-shapes (if uncertain? 16 0)
        total-bshares (if uncertain? 10 0)
        lflat (long-array 28)]
    (dotimes [j 3]
      (aset lflat j (long (nth [0 16 24] j)))
      (aset lflat (+ 3 j) (long (nth [0 2 3] j)))
      (aset lflat (+ 6 j) (long (nth [2 1 2] j)))
      (aset lflat (+ 9 j) (long (nth [0 0 1] j)))
      (aset lflat (+ 12 j) (long (nth [0 1 1] j)))
      (aset lflat (+ 15 j) (long (nth (if uncertain? [0 6 10] [0 0 0]) j)))
      (aset lflat (+ 18 j) (long (nth (if uncertain? [0 4 6] [0 0 0]) j))))
    (dotimes [j total-src]
      (aset lflat (+ 21 j) (long (nth [0 1 1 2 1] j))))
    (dotimes [j total-ch]
      (aset lflat (+ 26 j) (long (nth [0 1] j))))
    (let [wflat (double-array total-ch)
          _ (aset wflat 0 0.5)
          _ (aset wflat 1 0.75)
          pflat (double-array (* 8 nslots))
          alphaflat (double-array 40)
          calnflat (double-array (* nslots K))
          calposflat (double-array (* nslots K))
          calscale (double-array nslots)
          auxflat (double-array (+ total-shapes total-bshares))
          base-hf (double-array (* norder sc))
          decays (double-array [0.5 0.9])
          edges (double-array [0.05 0.25 0.6 1.0])
          dpar (double-array [1.0 20.0 0.15 1.0 0.95])
          ip (long-array [C sc S norder sims horizon from to
                          (if calib? 1 0) (if uncertain? 1 0)
                          (if has-shocks? 1 0) (if paths? 1 0)
                          K total-src total-shapes total-bshares])]
      (dotimes [ix nslots]
        (aset pflat ix (+ 0.2 (* 0.15 ix)))
        (aset pflat (+ nslots ix) (+ 0.5 (* 0.05 ix)))
        (aset pflat (+ (* 2 nslots) ix) (+ 0.8 (* 0.03 ix)))
        (aset pflat (+ (* 3 nslots) ix) (+ 0.7 (* 0.02 ix)))
        (aset pflat (+ (* 4 nslots) ix) (+ 0.5 (* 0.1 ix)))
        (aset pflat (+ (* 5 nslots) ix) (+ 0.8 (* 0.25 ix)))
        (aset pflat (+ (* 6 nslots) ix) (if (odd? ix) 1.0 0.0))
        (aset pflat (+ (* 7 nslots) ix)
              (if has-shocks? (+ 0.05 (* 0.01 ix)) 0.0)))
      (dotimes [i (alength alphaflat)]
        (aset alphaflat i (+ 0.03 (* 0.01 (mod i 7)))))
      (dotimes [i (alength calnflat)]
        (aset calnflat i (+ 0.1 (* 0.02 (mod i 5))))
        (aset calposflat i (+ 0.05 (* 0.01 (mod i 4)))))
      (dotimes [i nslots]
        (aset calscale i (+ 0.6 (* 0.1 i))))
      (when uncertain?
        (dotimes [i total-shapes]
          (aset auxflat i (+ 0.2 (* 0.07 i))))
        (dotimes [i total-bshares]
          (aset auxflat (+ total-shapes i)
                (+ 0.05 (* 0.02 i)))))
      (dotimes [i (alength base-hf)]
        (aset base-hf i (+ 0.05 (* 0.02 (mod i 5)))))
      (let [run (fn [native?]
                  (let [g (m/rng 123)
                        gs (m/rng 456)
                        sim-hf (double-array (* norder sc))
                        stateflat (double-array (* 3 nslots))
                        factors (double-array (if uncertain? total-shapes 0))
                        totalsflat (double-array (* norder sims C))
                        pathsflat (double-array (if paths? (* norder sims horizon C) 0))]
                    (if native?
                      (k/pnb-run-chunk! g gs base-hf sim-hf stateflat pflat alphaflat
                                        calnflat calposflat calscale auxflat factors
                                        lflat wflat decays edges totalsflat pathsflat ip dpar)
                      (k/pnb-run-chunk-pure! g gs base-hf sim-hf stateflat pflat alphaflat
                                             calnflat calposflat calscale auxflat factors
                                             lflat wflat decays edges totalsflat pathsflat ip dpar))
                    {:g (vec g) :gs (vec gs)
                     :simhf (bits sim-hf) :state (bits stateflat)
                     :factors (bits factors) :totals (bits totalsflat)
                     :paths (bits pathsflat)}))
            a (run false)
            b (run true)]
        (doseq [k [:g :gs :simhf :state :factors :totals :paths]]
          (is (= (get a k) (get b k))
              (str "pnb chunk " k " uncertain=" uncertain? " shocks=" has-shocks?
                   " calib=" calib? " paths=" paths? " horizon=" horizon)))))))

(deftest pnb-run-chunk-native-matches-pure-bit-exact
  (doseq [opts [[false false true false 1]
                [false false true false 3]
                [false false true true 2]
                [false true false true 2]
                [true true true true 2]
                [true false false true 1]]]
    (apply run-pnb-chunk-pair opts)))
