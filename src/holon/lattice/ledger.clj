(ns holon.lattice.ledger
  "A write-only forecast ledger: forecasts are issued before their outcomes
  are known, then resolved once and scored with proper scores (Brier and
  log loss). Nothing in the model reads the ledger; it is the record used to
  judge and compare forecasts.

  An entry:
    {:id 1 :t 0 :node \"dst\" :channel 0 :prob 0.42 :outcome nil
     :brier nil :log-loss nil :meta {...}}
  Entries are plain data; the ledger is a value with an append-only vector."
  (:refer-clojure :exclude [resolve]))

(defn make-ledger
  ([] {:next-id 1 :entries []})
  ([t] {:next-id 1 :entries [] :t t}))

(defn issue!
  "Record a forecast probability for a binary outcome. Returns [ledger' id]."
  [ledger {:keys [prob node channel meta t] :as forecast}]
  (when-not (<= 0.0 (double prob) 1.0)
    (throw (ex-info "probability must be in [0,1]" {:prob prob})))
  (let [id (long (:next-id ledger))
        entry (merge forecast
                     {:id id
                      :prob (double prob)
                      :outcome nil
                      :brier nil
                      :log-loss nil})]
    [(-> ledger
         (assoc :next-id (inc id))
         (update :entries conj entry))
     id]))

(defn resolve!
  "Resolve entry `id` with outcome 0/1 and attach its proper scores. An entry
  can be resolved only once. Returns ledger'."
  [ledger id outcome]
  (let [outcome (long outcome)]
    (when-not (or (= outcome 0) (= outcome 1))
      (throw (ex-info "binary outcome must be 0 or 1" {:outcome outcome})))
    (let [entries (:entries ledger)
          idx (dec (long id))
          e (when (and (>= idx 0) (< idx (count entries)))
              (nth entries idx))]
      (when (or (nil? e) (not= (:id e) (long id)))
        (throw (ex-info "no such forecast" {:id id})))
      (let [e e]
        (when (some? (:outcome e))
          (throw (ex-info "forecast already resolved (ledger is write-once)" {:id id})))
        (let [p (double (:prob e))
              eps 1e-12
              brier (* (- p outcome) (- p outcome))
              p-observed (if (= outcome 1) p (- 1.0 p))
              log-loss (- (Math/log (Math/max eps p-observed)))]
          (assoc-in ledger [:entries idx]
                    (assoc e :outcome outcome :brier brier :log-loss log-loss)))))))

(defn resolved [ledger]
  (filterv #(some? (:outcome %)) (:entries ledger)))

(defn scores
  "Summary over resolved entries: :n, :mean-brier, :mean-log-loss and
  calibration bins ({:lo :hi :n :mean-p :freq})."
  [ledger]
  (let [es (resolved ledger)
        n (count es)]
    (if (zero? n)
      {:n 0 :mean-brier nil :mean-log-loss nil :calibration []}
      (let [mean-brier (/ (reduce + (map :brier es)) (double n))
            mean-ll (/ (reduce + (map :log-loss es)) (double n))
            bins (for [[lo hi] [[0.0 0.2] [0.2 0.4] [0.4 0.6] [0.6 0.8] [0.8 1.0000001]]]
                   (let [in (filterv (fn [e]
                                       (let [p (:prob e)]
                                         (and (or (>= p lo) (and (= lo 0.0) (>= p 0.0)))
                                              (< p hi))))
                                     es)
                         k (count in)]
                     (when (pos? k)
                       {:lo lo :hi (min 1.0 hi) :n k
                        :mean-p (/ (reduce + (map :prob in)) (double k))
                        :freq (/ (reduce + (map :outcome in)) (double k))})))]
        {:n n
         :mean-brier mean-brier
         :mean-log-loss mean-ll
         :calibration (filterv some? bins)}))))
