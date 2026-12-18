(require '[holon.experts.blend :as blend]
         '[holon.memory.gla :as gla]
         '[holon.model.hybrid :as hybrid]
         '[holon.bench.lm :as lm])

(defn- smooth [k y]
  (let [p (double-array k)
        o (/ 0.15 (double (dec k)))]
    (dotimes [i k] (aset p i o))
    (aset p y 0.85)
    p))

(defn- uniform [k]
  (let [p (double-array k) u (/ 1.0 (double k))]
    (dotimes [i k] (aset p i u))
    p))

(defn- confident [k y]
  (let [p (uniform k)]
    (dotimes [i k] (aset p i (/ 0.01 (double (dec k)))))
    (aset p y 0.99)
    p))

(defn pool-run [seed temper discount k steps lucky]
  (let [rng (java.util.Random. seed)
        pool (blend/make-pool 2 {:temper temper :discount discount})
        [mixloss sigloss peak final briersig briermix]
        (loop [t 0 mixloss 0.0 sigloss 0.0 peak 0.0 bs 0.0 bm 0.0]
          (if (< t steps)
            (let [y (.nextInt rng k)
                  sp (smooth k y)
                  np (if (< t lucky)
                       (confident k y)
                       (uniform k))
                  mix (blend/observe! pool [sp np] (long y))
                  w (blend/weights pool)
                  bs (+ bs (loop [c 0 s 0.0]
                             (if (< c k)
                               (let [d (- (aget ^doubles sp c) (if (= c y) 1.0 0.0))]
                                 (recur (inc c) (+ s (* d d))))
                               s)))
                  bm (+ bm (loop [c 0 s 0.0]
                             (if (< c k)
                               (let [d (- (aget ^doubles mix c) (if (= c y) 1.0 0.0))]
                                 (recur (inc c) (+ s (* d d))))
                               s)))]
              (recur (inc t)
                     (+ mixloss (- (Math/log (Math/max 1e-300 (aget ^doubles mix y)))))
                     (+ sigloss (- (Math/log 0.85)))
                     (max peak (aget ^doubles w 1)) bs bm))
            (let [w (blend/weights pool)
                  nw (aget ^doubles w 1)]
              [mixloss sigloss peak nw bs bm])))]
    {:excess (/ (- mixloss sigloss) steps)
     :brier-excess (/ (- briermix briersig) steps)
     :peak peak
     :final-noise final}))

(let [seeds (range 20)
      k 4
      steps 400
      configs [[1.0 "uniform"] [0.5 "uniform"] [0.25 "uniform"]
               [1.0 "lucky"] [0.5 "lucky"] [0.25 "lucky"]]]
  (println "== synthetic pool: signal + uniform noise (400 steps, 20 seeds) ==")
  (doseq [temper [1.0 0.5 0.25]]
    (let [rs (map #(pool-run % temper 0.995 k steps 0) seeds)
          mean (fn [f] (/ (reduce + (map f rs)) (double (count rs))))]
      (println (format "temper %.2f excess %.4f brier-excess %.5f peak %.3f final-noise %.4f"
                       temper (mean :excess) (mean :brier-excess) (mean :peak) (mean :final-noise)))))
  (println "== synthetic pool: 2-step lucky start then uniform noise (400 steps, 20 seeds) ==")
  (doseq [temper [1.0 0.5 0.25]]
    (let [rs (map #(pool-run % temper 0.995 k steps 2) seeds)
          mean (fn [f] (/ (reduce + (map f rs)) (double (count rs))))]
      (println (format "temper %.2f excess %.4f brier-excess %.5f peak %.3f final-noise %.4f"
                       temper (mean :excess) (mean :brier-excess) (mean :peak) (mean :final-noise))))))

;; quick hybrid sequence check
(let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
            [0 1 2 4 5 3 0 1 2 4 5 3]
            [5 4 3 2 1 0 5 4 3 2 1 0]]
      seeds [61 62 63]]
  (println "== hybrid synthetic sequences (25 epochs, 3 seeds) ==")
  (doseq [temper [1.0 0.5 0.25]]
    (let [rs (for [seed seeds]
               (let [h0 (hybrid/make-hybrid {:vocab 6 :seed seed :pool-temper temper})
                     h (hybrid/train h0 seqs 25)
                     ev (hybrid/evaluate h seqs)
                     w (blend/weights (:pool h))]
                 {:loss (:hybrid-loss ev) :acc (:accuracy ev)
                  :w0 (aget ^doubles w 0) :w1 (aget ^doubles w 1)}))
          mean (fn [k] (/ (reduce + (map k rs)) (double (count rs))))]
      (println (format "temper %.2f hybrid-loss %.4f acc %.4f tm-w %.3f delta-w %.3f"
                       temper (mean :loss) (mean :acc) (mean :w0) (mean :w1))))))

;; quick real-text hybrid check on a bounded TinyStories slice
(let [tokens (lm/read-bytes "data/tinystories_valid_200k.txt")
      train (subvec tokens 0 600)
      val (subvec tokens 600 800)
      seeds [61 62 63]]
  (println "== hybrid byte LM-like check (TinyStories 600 train / 200 val bytes, 3 seeds) ==")
  (doseq [temper [1.0 0.5 0.25]]
    (let [rs (for [seed seeds]
               (let [h0 (hybrid/make-hybrid {:vocab 256 :seed seed :pool-temper temper})
                     h (hybrid/train h0 [train] 1)
                     ev (hybrid/evaluate h [val])
                     w (blend/weights (:pool h))]
                 {:loss (:hybrid-loss ev) :acc (:accuracy ev)
                  :w0 (aget ^doubles w 0) :w1 (aget ^doubles w 1)}))
          mean (fn [k] (/ (reduce + (map k rs)) (double (count rs))))]
      (println (format "temper %.2f hybrid-loss %.4f acc %.4f tm-w %.3f delta-w %.3f"
                       temper (mean :loss) (mean :acc) (mean :w0) (mean :w1))))))
