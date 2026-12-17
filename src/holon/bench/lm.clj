(ns holon.bench.lm
  "Small real-text language-modelling runs for the GLA block and simple
  baselines. Bytes are read raw (0..255) from a corpus slice; sequences are
  sampled from the training prefix, validation sequences are fixed
  non-overlapping chunks of the validation slice. Losses are nats per byte;
  bits per byte = nats / ln 2."
  (:require [holon.bench.baselines :as base]
            [holon.memory.gla :as gla]
            [holon.rng :as rng]))

(set! *unchecked-math* true)

(defn read-bytes
  "Raw bytes of a file as a vector of 0..255."
  [path]
  (let [bs (java.nio.file.Files/readAllBytes (.toPath (clojure.java.io/file path)))
        n (alength ^bytes bs)
        v (long-array n)]
    (dotimes [i n]
      (aset v i (bit-and (int (aget ^bytes bs i)) 255)))
    (vec v)))

(defn nats->bits ^double [^double nats] (/ nats (Math/log 2.0)))

(defn- validation-sequences [tokens val-start seq-len count-seqs]
  (mapv (fn [i] (subvec tokens (+ val-start (* i seq-len)) (+ val-start (* (inc i) seq-len))))
        (range count-seqs)))

(defn run-gla
  "Train a GLA model on bytes and evaluate it on held-out byte sequences.
  Options: :tokens :train-end :val-start :seq-len :steps :lr :dims {:vocab
  :d-in :d-k :d-v} :seed :val-seqs :log-every."
  [{:keys [tokens train-end val-start seq-len steps lr dims seed val-seqs log-every]
    :or {train-end 120000 val-start 120000 seq-len 32 steps 400 lr 0.01
         dims {:vocab 256 :d-in 12 :d-k 12 :d-v 12} seed 1 val-seqs 32 log-every 200}}]
  (let [model (gla/init-model (merge {:vocab 256 :d-in 12 :d-k 12 :d-v 12 :seed seed} dims))
        val-seqs* (validation-sequences tokens val-start seq-len val-seqs)
        r (rng/make-rng (inc (long seed)))
        init-metrics (gla/evaluate model val-seqs*)
        train-seq (fn []
                    (let [start (rng/next-int! r (inc (- (long train-end) (long seq-len))))]
                      (subvec tokens start (+ start (long seq-len)))))
        log (atom [{:step 0 :val-loss (:loss init-metrics)}])
        model
        (loop [i 0 m model last-loss nil]
          (if (< i (long steps))
            (let [res (gla/train-step! m (train-seq) {:lr (double lr)})
                  m (:model res)]
              (when (and log-every (pos? (mod (inc i) (long log-every))))
                nil)
              (if (and log-every (zero? (mod (inc i) (long log-every))))
                (swap! log conj {:step (inc i) :val-loss (:loss (gla/evaluate m val-seqs*))}))
              (recur (inc i) m (:loss res)))
            m))
        final (gla/evaluate model val-seqs*)
        final (assoc final :bpb (nats->bits (:loss final)))]
    {:initial (assoc init-metrics :bpb (nats->bits (:loss init-metrics)))
     :final final
     :log @log
     :steps steps}))

(defn run-bigram
  "Bigram baseline on the same split: trained on transitions in
  tokens[0..train-end), evaluated on the same validation sequences."
  [{:keys [tokens train-end val-start seq-len val-seqs]
    :or {train-end 120000 val-start 120000 seq-len 32 val-seqs 32}}]
  (let [train-seq (subvec tokens 0 train-end)
        val-seqs* (validation-sequences tokens val-start seq-len val-seqs)
        m (base/bigram-fit [train-seq] 256)
        ev (base/bigram-evaluate m val-seqs*)]
    (assoc ev :bpb (nats->bits (:loss ev)))))

(defn -main [& args]
  (let [files (if (seq args) args ["data/tinystories_valid_200k.txt" "data/enwik8_200k.txt"])]
    (doseq [f files]
      (println "==" f)
      (let [tokens (read-bytes f)
            n (count tokens)
            train-end (min 120000 (- n 20000))
            val-start (- n 10000)
            opts {:tokens tokens :train-end train-end :val-start val-start
                  :seq-len 32 :steps 800 :lr 0.01
                  :dims {:vocab 256 :d-in 12 :d-k 12 :d-v 12}
                  :seed 1 :val-seqs 32 :log-every 200}
            g (run-gla opts)
            b (run-bigram opts)]
        (println "bigram  :" (select-keys b [:loss :bpb :accuracy]))
        (println "gla init:" (:initial g))
        (doseq [entry (:log g)] (println "  step" (:step entry) "val-nats" (:val-loss entry) "bpb" (nats->bits (:val-loss entry))))
        (println "gla final:" (:final g))))))
