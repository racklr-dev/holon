;; Round 5 GLA FFN/SWA ablation runner (run from the repo root):
;;   jolt -A:bench bench/scripts/gla-ablation.clj
;; Prints per-run JSON-ish rows with 32-chunk and 256-chunk validation metrics
;; for the baseline, FFN, SWA and combined variants plus matched-parameter
;; plain-GLA controls. Needs the data slices from bench/scripts/fetch-lm-data.sh.
(require '[holon.bench.lm :as lm]
         '[holon.memory.gla :as gla])

(defn val-seqs [tokens val-start seq-len n]
  (mapv (fn [i]
          (subvec tokens
                  (+ (long val-start) (* (long i) (long seq-len)))
                  (+ (long val-start) (* (long (inc i)) (long seq-len)))))
        (range n)))

(defn run-row [f seed steps seq-len train-end val-offset dims]
  (let [tokens (lm/read-bytes f)
        n (count tokens)
        train-end (min train-end (- n 20000))
        val-start (- n val-offset)
        opts {:tokens tokens :train-end train-end :val-start val-start
              :seq-len seq-len :steps steps :lr 0.01 :dims dims
              :seed seed :val-seqs 256 :log-every nil}
        g (lm/run-gla opts)
        model (:model g)
        ev32 (gla/evaluate model (val-seqs tokens val-start seq-len 32))
        b (lm/run-bigram opts)]
    {:file f :seed seed :dims dims :params (:params g)
     :bpb32 (lm/nats->bits (:loss ev32)) :acc32 (:accuracy ev32)
     :bpb256 (get-in g [:final :bpb]) :acc256 (get-in g [:final :accuracy])
     :bigram-bpb (:bpb b) :bigram-acc (:accuracy b)}))

(def small-configs
  [[:baseline {:vocab 256 :d-in 12 :d-k 12 :d-v 12}]
   [:matched-swa {:vocab 256 :d-in 13 :d-k 15 :d-v 12}]
   [:swa {:vocab 256 :d-in 12 :d-k 12 :d-v 12 :swa-window 16}]
   [:matched-ffn {:vocab 256 :d-in 13 :d-k 12 :d-v 14}]
   [:ffn {:vocab 256 :d-in 12 :d-k 12 :d-v 12 :d-ff 24}]
   [:matched-both {:vocab 256 :d-in 14 :d-k 14 :d-v 14}]
   [:both {:vocab 256 :d-in 12 :d-k 12 :d-v 12 :d-ff 24 :swa-window 16}]])

(def large-configs
  [[:baseline {:vocab 256 :d-in 24 :d-k 16 :d-v 16}]
   [:matched-swa {:vocab 256 :d-in 25 :d-k 18 :d-v 18}]
   [:swa {:vocab 256 :d-in 24 :d-k 16 :d-v 16 :swa-window 32}]
   [:matched-ffn {:vocab 256 :d-in 24 :d-k 20 :d-v 20}]
   [:ffn {:vocab 256 :d-in 24 :d-k 16 :d-v 16 :d-ff 32}]
   [:matched-both {:vocab 256 :d-in 28 :d-k 16 :d-v 20}]
   [:both {:vocab 256 :d-in 24 :d-k 16 :d-v 16 :d-ff 32 :swa-window 32}]])

(println "== small 200KB seeds 1-3, 2000 steps ==")
(doseq [f ["data/tinystories_valid_200k.txt" "data/enwik8_200k.txt"]
        seed [1 2 3]
        [label dims] small-configs]
  (let [r (run-row f seed 2000 32 120000 10000 dims)]
    (println (pr-str (assoc r :label label)))))

(println "== large 1MB seed 1, 2000 steps ==")
(doseq [f ["data/tinystories_valid_1m.txt" "data/enwik8_1m.txt"]
        [label dims] large-configs]
  (let [r (run-row f 1 2000 48 800000 100000 dims)]
    (println (pr-str (assoc r :label label)))))
