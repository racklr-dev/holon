(require '[holon.memory.gla :as cg])
(set! *warn-on-reflection* true)
(def N 4) (def nwin 1) (def steps 100000) (def L 4)
(def V 256) (def di 128) (def dk 128) (def dv 128) (def K 3) (def dff 1024) (def W 64) (def dswa 16)
(def ptot 609727) (def n (* L ptot))
(defn read-flat [f n] (let [a (double-array n) f (java.io.File. f)] (while (< (.length f) (* 8 n)) (Thread/sleep 50)) (with-open [in (java.io.DataInputStream. (java.io.FileInputStream. f))] (dotimes [i n] (aset a i (.readDouble in)))) a))
(defn write-flat [f a] (let [^java.io.DataOutputStream out (java.io.DataOutputStream. (java.io.FileOutputStream. f))] (dotimes [k (alength a)] (.writeDouble out (aget a k))) (.close out)))
(def P (double-array n))
(let [pf (java.io.File. "/tmp/p-wide.bin")]
  (if (.exists pf) (let [Pl (read-flat "/tmp/p-wide.bin" n)] (dotimes [l L] (dotimes [i ptot] (aset P (+ (* l ptot) i) (aget Pl (+ (* l ptot) i))))))))
(def m1 (double-array n)) (def v1 (double-array n))
(def t (atom 0))
(def lr 5e-4) (def clip 1000.0) (def b1 0.9) (def b2 0.999) (def eps 1e-8)
(write-flat "/tmp/p-wide.bin" P)
(def t0 (System/currentTimeMillis))
(loop [s 0 prev nil stalls 0]
  (when (and (< s steps) (< (- (System/currentTimeMillis) t0) (* 3 60 60 1000)))
    (def ps (doall (map (fn [i] (.start (ProcessBuilder. [(str (System/getProperty "user.home") "/.local/bin/jolt") "bench/scripts/grad-worker-resident.clj" (str "/tmp/r" i ".bin") "/tmp/p-wide.bin" (str (+ 100 s)) (str nwin)]))) (range N))))
    (doseq [p ps] (.waitFor p))
    (def Gsum (double-array n))
    (doseq [i (range N)]
      (let [g (read-flat (str "/tmp/r" i ".bin") n)]
        (dotimes [k n] (aset Gsum k (+ (aget Gsum k) (aget g k))))))
    (let [gn (Math/sqrt (reduce + (map (fn [x] (* x x)) Gsum)))]
      (when (> gn clip) (dotimes [k n] (aset Gsum k (/ (aget Gsum k) gn)))))
    (swap! t inc)
    (let [tt (double @t) c1 (- 1 (Math/pow b1 tt)) c2 (- 1 (Math/pow b2 tt))]
      (dotimes [k n]
        (let [g (/ (aget Gsum k) N)
              m (+ (* b1 (aget m1 k)) (* (- 1 b1) g))
              v (+ (* b2 (aget v1 k)) (* (- 1 b2) g g))]
          (aset m1 k m) (aset v1 k v)
          (aset P k (- (aget P k) (* lr (/ (/ m c1) (+ (Math/sqrt (/ v c2)) eps))))))))
    (write-flat "/tmp/p-wide.bin" P)
    (println "step" s "gnorm" (Math/sqrt (reduce + (map (fn [x] (* x x)) Gsum))))
    (let [stalls (if (and prev (< (Math/abs (- prev 0.0)) 0.002)) (inc stalls) 0)]
      (when (< stalls 60) (recur (inc s) 0.0 stalls))))
(println "resident-train done")
)