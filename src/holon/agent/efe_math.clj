(ns holon.agent.efe-math
  "Shared Expected Free Energy predictive math and step assembly for dense
  action-model rollouts and sparse option-aware predictive steps."
  (:require [holon.agent.efe-extensions :as ext]
            [holon.agent.preference :as preference]
            [holon.numeric :as numeric]
            [holon.region.belief :as belief]))

(set! *unchecked-math* true)

(def min-horizon 2)
(def max-horizon 5)
(def default-horizon 3)
(def default-gamma 0.95)
(def default-beta 1.0)
(def default-planning-temperature 1.0)
(def default-beam-width 4)
(def default-parameter-novelty-weight 1.0)

(defn finite-number? [x]
  (and (number? x)
       (let [d (double x)]
         (and (== d d) (< (Math/abs d) Double/POSITIVE_INFINITY)))))

(defn check-vector [label v n]
  (when-not (and (sequential? v) (= (count v) (long n))
                 (every? finite-number? v))
    (throw (ex-info (str label " must be a finite numeric vector of length " n)
                    {:error :invalid-efe-input :field label
                     :value v :expected n})))
  (mapv double v))

(defn preference-distribution
  "P_g(o) = softmax(beta * log-preference C_g(o))."
  [preferences beta]
  (let [prefs (vec preferences)
        b (double beta)
        _ (when-not (and (finite-number? beta) (pos? b))
            (throw (ex-info "preference beta must be positive finite"
                            {:error :invalid-efe-input :beta beta})))
        _ (when-not (and (seq prefs) (every? finite-number? prefs))
            (throw (ex-info "preferences must be a non-empty finite numeric vector"
                            {:error :invalid-efe-input :preferences preferences})))
        n (count prefs)
        z (double-array n)]
    (dotimes [i n] (aset z i (* b (double (nth prefs i)))))
    (vec (numeric/softmax-region n z))))

(defn- cost-of-action [costs action]
  (let [c (cond
            (nil? costs) 0.0
            (number? costs) (double costs)
            (map? costs) (double (get costs action 0.0))
            (sequential? costs) (if (and (>= (long action) 0)
                                         (< (long action) (count costs)))
                                  (double (nth costs (long action)))
                                  0.0)
            :else (throw (ex-info "costs must be a number, map or vector"
                                  {:error :invalid-efe-input :costs costs})))
        c (double c)]
    (when-not (finite-number? c)
      (throw (ex-info "action cost must be finite"
                      {:error :invalid-efe-input :action action :cost c})))
    c))

(defn- kl-divergence
  "KL(q || p) for finite probability vectors, skipping zero q terms."
  ^double [q p]
  (loop [i 0 acc 0.0]
    (if (< i (count q))
      (let [qi (double (nth q i))
            pi (double (nth p i))]
        (cond
          (and (<= qi 0.0) (<= pi 1e-300)) (recur (inc i) acc)
          (<= qi 0.0) (recur (inc i) acc)
          (<= pi 0.0) (recur (inc i) (+ acc 1.0e12))
          :else (recur (inc i)
                       (+ acc (* qi (Math/log (/ qi pi)))))))
      acc)))

(defn- digamma ^double [^double x]
  (loop [v x acc 0.0]
    (if (< v 8.0)
      (recur (+ v 1.0) (- acc (/ 1.0 v)))
      (let [iv (/ 1.0 v)
            iv2 (* iv iv)]
        (+ acc (- (Math/log v) (* 0.5 iv) (* (/ 1.0 12.0) iv2))
           (* (/ 1.0 120.0) iv2 iv2)
           (- (* (/ 1.0 252.0) iv2 iv2 iv2)))))))

(defn- dirichlet-row-alphas [model action state]
  (belief/validate-action-model model)
  (let [S (long (:states model))
        O (long (:outcomes model))
        a (long action)
        s (long state)
        _ (when-not (and (>= a 0) (< a (long (:actions model))))
            (throw (ex-info "action model action out of range"
                            {:error :invalid-action-model :action action})))
        _ (when-not (and (>= s 0) (< s S))
            (throw (ex-info "action model state out of range"
                            {:error :invalid-action-model :state state})))
        prior (double (:prior model))
        base (* (+ (* a S) s) O)]
    (vec (for [o (range O)]
           (+ prior (double (nth (:outcome-counts model) (+ base o))))))))

(defn- dirichlet-novelty-value [alphas]
  (let [total (reduce + 0.0 alphas)
        q (mapv #(/ (double %) total) alphas)
        h (preference/entropy q)
        psi-total (digamma (+ total 1.0))
        e-term (reduce + 0.0
                       (for [o (range (count q))
                             :let [qo (double (nth q o))
                                   ao (double (nth alphas o))]]
                         (* qo (- (digamma (+ ao 1.0)) psi-total))))]
    (max 0.0 (+ h e-term))))

(defn dirichlet-row-novelty
  "Expected parameter information gain about one outcome Dirichlet row from
  one additional outcome draw (closed-form expected entropy difference)."
  ^double [model action state]
  (dirichlet-novelty-value (dirichlet-row-alphas model action state)))

(defn dirichlet-parameter-novelty
  "Public helper: posterior Dirichlet parameter novelty for (action,state)."
  [model action state]
  (dirichlet-row-novelty model action state))

(defn dirichlet-novelty-from-counts
  "Posterior Dirichlet parameter novelty from dense outcome counts and a
  symmetric positive prior."
  [counts prior]
  (let [p (double prior)]
    (when-not (and (finite-number? p) (pos? p))
      (throw (ex-info "Dirichlet prior must be positive finite"
                      {:error :invalid-efe-input :prior prior})))
    (when-not (and (sequential? counts)
                   (every? #(and (finite-number? %)
                                 (>= (double %) 0.0)) counts))
      (throw (ex-info "Dirichlet counts must be finite non-negative"
                      {:error :invalid-efe-input :counts counts})))
    (dirichlet-novelty-value (mapv #(+ p (double %)) counts))))

(defn- check-index! [label i n]
  (let [i (long i)]
    (when-not (and (>= i 0) (< i (long n)))
      (throw (ex-info (str "EFE " label " out of range")
                      {:error :invalid-efe-input :label label
                       :value i :limit n})))
    i))

(defn normalize-belief [prep state-belief]
  (let [S (long (:states prep))
        b (check-vector :state-belief state-belief S)]
    (when-not (every? #(>= (double %) 0.0) b)
      (throw (ex-info "state-belief must be non-negative"
                      {:error :invalid-efe-input :state-belief state-belief})))
    (let [bsum (reduce + 0.0 b)]
      (when-not (> bsum 0.0)
        (throw (ex-info "state-belief must have positive mass"
                        {:error :invalid-efe-input :state-belief state-belief})))
      (mapv #(/ (double %) bsum) b))))

(defn- term-weights [opts]
  (let [rw (double (or (:risk-weight opts) 1.0))
        iw (double (or (:info-gain-weight opts) 1.0))
        cw (double (or (:cost-weight opts) 1.0))
        intw (double (or (:intrinsic-weight opts) 1.0))
        pw (double (or (:parameter-novelty-weight opts)
                       default-parameter-novelty-weight))]
    (when-not (every? #(and (finite-number? %) (>= (double %) 0.0))
                      [rw iw cw intw pw])
      (throw (ex-info "EFE term weights must be finite non-negative"
                      {:error :invalid-efe-input})))
    {:rw rw :iw iw :cw cw :intw intw :pw pw}))

(defn- action-intrinsic [opts a]
  (let [ib (:intrinsic-bonus opts)
        intrinsic (cond
                    (nil? ib) 0.0
                    (map? ib) (double (get ib a 0.0))
                    (sequential? ib) (double (get (vec ib) a 0.0))
                    :else (throw (ex-info "EFE :intrinsic-bonus must be a map or vector"
                                          {:error :invalid-efe-input})))]
    (when-not (and (finite-number? intrinsic) (>= intrinsic 0.0))
      (throw (ex-info "EFE intrinsic bonus must be finite non-negative"
                      {:error :invalid-efe-input :action a :bonus intrinsic})))
    intrinsic))

(defn- outcome-dist [rows b]
  (let [O (count (first rows))
        S (count b)
        raw (vec (for [o (range O)]
                   (reduce + 0.0
                           (for [s (range S)]
                             (* (double (nth b s))
                                (double (nth (nth rows s) o)))))))
        total (reduce + 0.0 raw)]
    (mapv #(/ (double %) (if (pos? total) total 1.0)) raw)))

(defn- predictive-values [rows b prefs beta]
  (let [q-o (outcome-dist rows b)
        p-g (preference-distribution prefs beta)
        scaled (mapv #(* beta (double %)) prefs)
        exp-util (preference/expected-utility q-o scaled)
        risk (kl-divergence q-o p-g)
        ambiguity (reduce + 0.0
                          (for [s (range (count b))]
                            (* (double (nth b s))
                               (preference/entropy (nth rows s)))))
        entropy-q (preference/entropy q-o)]
    {:q-o q-o :exp-util exp-util :pragmatic (- (double exp-util))
     :risk risk :ambiguity ambiguity :entropy-q entropy-q}))

(defn- next-belief [tm b]
  (let [S (count b)]
    (vec (for [sp (range S)]
           (reduce + 0.0
                   (for [s (range S)]
                     (* (double (nth b s))
                        (double (nth (nth tm s) sp)))))))))

(defn- fallback-step? [observations opts]
  (or (true? (:fallback? opts))
      (< (long observations)
         (long (or (:min-observations opts) 1)))))

(defn- latent-efe [pv info w fallback?]
  (if fallback?
    (double (:pragmatic pv))
    (- (* (double (:rw w)) (double (:pragmatic pv)))
       (* (double (:iw w)) (double info)))))

(defn- step-cost-duration [opts action]
  (let [cost (cost-of-action (:costs opts) action)
        gamma (double (or (:gamma opts) default-gamma))
        dp (ext/duration-plan opts action gamma cost)]
    {:cost cost
     :dp dp
     :term (if dp (double (:duration-cost dp)) cost)}))

(defn- step-total [{:keys [latent w cost-term pn intrinsic td risk ad]}]
  (let [base (+ latent (* (double (:cw w)) (double cost-term))
                (- (* (double (:pw w)) pn))
                (- (* (double (:intw w)) intrinsic))
                (double (or (:risk-penalty risk) 0.0)))
        with-td (if td (+ base (double (:top-down td))) base)]
    (if ad (+ with-td (double (:term ad))) with-td)))

(defn- base-terms
  [{:keys [pv info pn cost intrinsic latent-efe total-efe fallback? method]}]
  {:expected-utility (double (:exp-util pv))
   :pragmatic-cost (double (:pragmatic pv))
   :risk (double (:risk pv))
   :ambiguity (double (:ambiguity pv))
   :info-gain info
   :parameter-novelty pn
   :kl (double (:risk pv))
   :entropy (double (:entropy-q pv))
   :cost cost
   :intrinsic-bonus intrinsic
   :efe latent-efe
   :total-efe total-efe
   :fallback? (boolean fallback?)
   :method method})

(defn- risk-terms [risk]
  (when risk
    {:failure-risk (double (:failure-risk risk 0.0))
     :expected-damage (double (:expected-damage risk 0.0))
     :risk-penalty (double (:risk-penalty risk 0.0))}))

(defn- step-terms [{:keys [dp td risk ad] :as m}]
  (cond-> (merge (base-terms m) (risk-terms risk))
    dp (assoc :expected-duration (:expected-duration dp)
              :duration-discount (:duration-discount dp)
              :duration-cost (:duration-cost dp))
    td (assoc :top-down (:top-down td)
              :state-prior-scalar (:state-prior-scalar td))
    ad (merge (ext/anti-dwell-term ad))))

(defn- step-result [{:keys [action b b-next rows q-o fb? method dp terms]}]
  (cond-> {:action action :state-belief b :outcome-dist q-o
           :outcome-likelihood rows :next-state-belief b-next
           :fallback? (boolean fb?) :method method :terms terms}
    dp (assoc :duration (:expected-duration dp)
              :duration-discount (:duration-discount dp))))

(defn- step-assembly
  [{:keys [action b b-next pv info pn-raw observations opts]}]
  (let [w (term-weights opts)
        fb? (fallback-step? observations opts)
        latent (latent-efe pv info w fb?)
        pn (if fb? 0.0 (double pn-raw))
        cd (step-cost-duration opts action)
        td (ext/top-down-term (ext/state-prior-plan opts (count b)) b-next)
        ad (ext/anti-dwell-plan opts b b-next)
        intrinsic (action-intrinsic opts action)]
    {:w w :fb? fb? :latent latent :pn pn :cd cd :td td :ad ad
     :intrinsic intrinsic}))

(defn assemble-step
  "Assemble a step result/terms map from precomputed predictive quantities."
  [{:keys [action b b-next rows q-o pv info pn-raw observations opts]
    :as ctx}]
  (let [{:keys [w fb? latent pn cd td ad intrinsic]} (step-assembly ctx)
        risk (:risk ctx)
        total (step-total {:latent latent :w w :cost-term (:term cd)
                           :pn pn :intrinsic intrinsic :td td :risk risk
                           :ad ad})
        method (if fb? :posterior-payoff
                   :latent-state-risk-ambiguity-info-gain)
        terms (step-terms {:pv pv :info info :pn pn :cost (:cost cd)
                           :intrinsic intrinsic :latent-efe latent
                           :total-efe total :fallback? fb? :method method
                           :dp (:dp cd) :td td :risk risk :ad ad})]
    (step-result {:action action :b b :b-next b-next :rows rows :q-o q-o
                  :fb? fb? :method method :dp (:dp cd) :terms terms})))

(defn- prepared-row [prep a opts]
  (let [rows (get-in prep [:outcome-likelihoods a])
        tm (get-in prep [:transition-matrices a])
        novs (get-in prep [:parameter-novelty a])
        b (normalize-belief prep (:state-belief opts))
        prefs (check-vector :preferences (:preferences opts) (long (:outcomes prep)))
        beta (double (or (:beta opts) default-beta))
        pv (predictive-values rows b prefs beta)
        b-next (next-belief tm b)
        pn-raw (reduce + 0.0
                       (for [s (range (long (:states prep)))]
                         (* (double (nth b s)) (double (nth novs s)))))]
    {:action a :b b :b-next b-next :rows rows :pv pv
     :info (preference/info-gain rows b) :pn-raw pn-raw}))

(defn step-efe-prepared
  [prep {:keys [action state-belief preferences opts]}]
  (let [a (check-index! "action" action (:actions prep))
        r (prepared-row prep a {:state-belief state-belief
                                :preferences preferences :beta (:beta opts)})]
    (assemble-step (merge r {:q-o (:q-o (:pv r)) :info (:info r)
                             :pn-raw (:pn-raw r) :action a
                             :observations (long (:observations prep 0))
                             :opts opts}))))

(defn- one-hot-belief [S s]
  (vec (for [i (range S)] (if (= i s) 1.0 0.0))))

(defn- outcome-pv [q-o prefs beta]
  (let [p-g (preference-distribution prefs beta)
        scaled (mapv #(* beta (double %)) prefs)
        exp-util (preference/expected-utility q-o scaled)
        ambiguity (preference/entropy q-o)]
    {:q-o q-o :exp-util exp-util :pragmatic (- (double exp-util))
     :risk (kl-divergence q-o p-g) :ambiguity ambiguity
     :entropy-q ambiguity}))


(defn step-efe-predictive
  "One-step EFE for a known (one-hot) state from an option predictive row."
  [predictive preferences opts]
  (let [S (long (:states predictive))
        s (check-index! "predictive state" (:state-index predictive 0) S)
        probs (:outcome-probs predictive)
        O (long (or (:outcomes predictive) (count probs)))
        q-o (check-vector :outcome-probs probs O)
        b-next (check-vector :next-state-belief (:next-state-belief predictive) S)
        prefs (check-vector :preferences preferences O)
        beta (double (or (:beta opts) default-beta))
        pv (outcome-pv q-o prefs beta)]
    (assemble-step {:action 0 :b (one-hot-belief S s) :b-next b-next
                    :rows [q-o] :q-o q-o :pv pv :info 0.0
                    :risk (:risk predictive)
                    :pn-raw (double (:parameter-novelty predictive 0.0))
                    :observations (long (or (:observations predictive) 0))
                    :opts opts})))
