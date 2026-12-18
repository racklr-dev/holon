(ns holon.bench.lm-suite
  "Scriptable real-text benchmark presets matching docs/LM-RESULTS.md.
  Each preset runs GLA for the documented shapes and budgets; the torch
  baselines are run separately by bench/scripts/run-lm-bench.sh."
  (:require [holon.bench.lm :as lm]))

(def small-files ["data/tinystories_valid_200k.txt" "data/enwik8_200k.txt"])
(def large-files ["data/tinystories_valid_1m.txt" "data/enwik8_1m.txt"])

(defn run-small
  "Small 200 KB comparison: d-in/d-k/d-v 12, 2,000 steps, seeds 1-3,
  256 validation chunks."
  ([] (run-small {}))
  ([{:keys [files seeds steps val-seqs] :or {files small-files seeds [1 2 3]
                                              steps 2000 val-seqs 256}}]
   (for [f files
         :let [tokens (lm/read-bytes f)
               n (count tokens)]
         seed seeds]
     (let [opts {:tokens tokens :train-end (min 120000 (- n 20000))
                 :val-start (- n 10000) :seq-len 32 :steps steps :lr 0.01
                 :dims {:vocab 256 :d-in 12 :d-k 12 :d-v 12}
                 :seed seed :val-seqs val-seqs :log-every nil}
           g (lm/run-gla opts)
           b (lm/run-bigram opts)]
       {:file f :seed seed :steps steps :val-seqs val-seqs
        :params (:params g)
        :gla-bpb (get-in g [:final :bpb])
        :gla-acc (get-in g [:final :accuracy])
        :bigram-bpb (:bpb b) :bigram-acc (:accuracy b)}))))

(defn run-large
  "1 MB comparison: d-in 24, d-k/d-v 16, sequence 48, 2,000 steps, seeds 1-3
  (the report table had seed 1 only), 256 validation chunks."
  ([] (run-large {}))
  ([{:keys [files seeds steps val-seqs] :or {files large-files seeds [1 2 3]
                                              steps 2000 val-seqs 256}}]
   (for [f files
         :let [tokens (lm/read-bytes f)
               n (count tokens)]
         seed seeds]
     (let [opts {:tokens tokens :train-end (min 800000 (- n 100000))
                 :val-start (- n 100000) :seq-len 48 :steps steps :lr 0.01
                 :dims {:vocab 256 :d-in 24 :d-k 16 :d-v 16}
                 :seed seed :val-seqs val-seqs :log-every nil}
           g (lm/run-gla opts)
           b (lm/run-bigram opts)]
       {:file f :seed seed :steps steps :val-seqs val-seqs
        :params (:params g)
        :gla-bpb (get-in g [:final :bpb])
        :gla-acc (get-in g [:final :accuracy])
        :bigram-bpb (:bpb b) :bigram-acc (:accuracy b)}))))

(defn run-long
  "Long-passage evaluation on 16 whole 1,024-byte passages: both GLA and the
  bigram are scored on the exact same passage bytes."
  ([] (run-long {}))
  ([{:keys [files seed] :or {files large-files seed 1}}]
   (for [f files
         :let [tokens (lm/read-bytes f)]]
     (assoc (lm/run-long-passage
             {:tokens tokens :train-end 800000 :val-start 900000
              :seq-len 128 :train-steps 1000 :lr 0.01
              :dims {:vocab 256 :d-in 24 :d-k 16 :d-v 16}
              :seed seed :passage-len 1024 :passage-count 16
              :log-every nil})
            :file f :seed seed))))

(defn -main [& args]
  (let [mode (or (first args) "small")]
    (doseq [row (case mode
                  "small" (run-small)
                  "large" (run-large)
                  "long" (run-long)
                  (throw (ex-info "usage: small|large|long" {:mode mode})))]
      (println (pr-str row)))))
