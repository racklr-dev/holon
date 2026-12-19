(ns holon.region.cross-domain-test
  (:require [clojure.test :refer [deftest is testing]]
            [clojure.edn :as edn]
            [holon.bench.s1c-c0-fixtures :as fx]
            [holon.bench.spatial-eval :as ev]
            [holon.region.state :as st]
            [holon.region.input :as input]
            [holon.region.affinity :as aff]
            [holon.region.ids :as ids]
            [holon.region.schema :as schema]
            [holon.region.checkpoint :as cp]))

(defn- approx= [a b] (< (Math/abs (- (double a) (double b))) 1e-9))
(defn- enc [s] (cp/encode (cp/checkpoint s)))
(defn- reg-members [state]
  (into {} (for [[rid r] (:regions state)] [rid (set (:members r))])))
(defn- structural-ledger-after [state t]
  (filterv #(and (> (long (:tx-id % 0)) t)
                 (contains? #{:birth :split :merge :death :placement
                              :slot-alloc :slot-retire :code-space-expand}
                            (:kind %)))
           (:ledger state)))
(defn- col-set [a b] (set (map fx/col (range a b))))

(deftest doom-like-exact-variants-stats-and-structure
  (let [variants [:full :withheld-channel-ids :withheld-modality-anchors
                  :withheld-self-label :swapped-self-label
                  :swapped-action-efference :withheld-all-hints :shuffled-anchors]
        full (fx/doom-like :full)
        full-state (:state full)
        blocks #{#{:col:0 :col:1 :col:2 :col:3}
                 #{:col:4 :col:5 :col:6 :col:7}
                 #{:col:8 :col:9 :col:10 :col:11}
                 #{:col:12 :col:13 :col:14 :col:15}}
        exact-members {:region:0 #{:col:0 :col:1 :col:2 :col:3}
                       :region:1 #{:col:4 :col:5 :col:6 :col:7}
                       :region:2 #{:col:8 :col:9 :col:10 :col:11}
                       :region:3 #{:col:12 :col:13 :col:14 :col:15}}]
    (is (= 16 (count (:entities full))))
    (is (= 200 (count (:events full))))
    (is (= {:action {:a1 66 :a0 134} :efference {:e1 40 :e0 160}}
           (:sufficient-stats full)))
    (is (= {:action {:a1 66 :a0 134} :efference {:e1 40 :e0 160}
            :hit? {0 172 1 28} :pickup? {0 182 1 18}}
           (:stats full)))
    (doseq [v variants]
      (let [d (fx/doom-like v)
            s (:state d)
            cols (:columns s)
            events (:events d)
            input-map (:input d)]
        (is (map? (input/validate-input input-map)) (str "doom input valid " v))
        (is (= 200 (count events)))
        (is (= 16 (count cols)) (str "doom cols " v))
        (doseq [i (range 16)]
          (let [c (get cols (fx/col i))]
            (is (= (keyword (str "e" i)) (:atom c)) (str v " atom " i))
            (is (= (+ 5 (quot i 4)) (:birth-event c)) (str v " birth " i))))
        (is (= #{:region:0 :region:1 :region:2 :region:3}
               (set (keys (:regions s)))))
        (is (= exact-members (reg-members s)) (str "doom members " v))
        (is (= blocks (set (vals (reg-members s)))))
        (is (every? #(<= (long (:birth-event %)) 110) (vals (:regions s)))
            (str "doom region births <=110 " v))
        (is (empty? (filter #(contains? #{:merge :split :death} (:kind %))
                            (:ledger s)))
            (str "doom no merge/split/death " v))
        (is (empty? (structural-ledger-after s 140))
            (str "doom no transitions after140 " v))
        (is (every? (fn [[[a b] e]]
                      (let [ia (parse-long (subs (name (:atom (get cols a))) 1))
                            ib (parse-long (subs (name (:atom (get cols b))) 1))]
                        (or (= (quot ia 4) (quot ib 4))
                            (not (:active? e)))))
                    (:edges (:affinity s)))
            (str "doom no cross-group active edges " v))
        (case v
          :withheld-channel-ids
          (do
            (is (= [:ch-0 :ch-1 :ch-2 :ch-3]
                   (mapv (:channel-map d) (:channel-order d))))
            (doseq [ev events]
              (is (= #{:ch-0 :ch-1 :ch-2 :ch-3} (set (keys (:channels ev)))))
              (is (not (contains? (:channels ev) :action)))
              (is (not (contains? (:channels ev) :efference)))))
          :withheld-self-label
          (do
            (is (= s full-state))
            (is (nil? (:self-label d)))
            (is (not-any? #(contains? % :self-label?) (:entities d))))
          :swapped-self-label
          (do
            (is (= s full-state))
            (is (= :e1 (:self-label d)))
            (let [lbls (filterv #(:self-label? %) (:entities d))]
              (is (= 1 (count lbls)))
              (is (= :e1 (:id (first lbls))))))
          :shuffled-anchors
          (do
            (is (= s full-state))
            (is (not= (:coordinates full) (:coordinates d)))
            (is (= 16 (count (:coordinates d)))))
          :withheld-modality-anchors
          (do
            (is (= s full-state))
            (is (nil? (:coordinates d))))
          :withheld-all-hints
          (do
            (is (= blocks (set (vals (reg-members s)))))
            (is (nil? (:coordinates d))))
          :swapped-action-efference
          (do
            (is (= s full-state))
            (is (= {:action {:e1 40 :e0 160}
                    :efference {:a1 66 :a0 134}}
                   (:sufficient-stats d)))
            (doseq [[fe se] (map vector (:events full) events)]
              (is (= (get-in fe [:actions :efference])
                     (get-in se [:actions :action])))
              (is (= (get-in fe [:actions :action])
                     (get-in se [:actions :efference])))))
          :full
          (do
            (is (= :e0 (:self-label d)))
            (is (= 16 (count (:coordinates d))))
            (doseq [ev events]
              (is (= #{:action :efference :hit? :pickup?} (set (keys (:channels ev))))))))
        ;; deterministic same-seed state equality for each variant
        (is (= s (:state (fx/doom-like v))) (str "doom deterministic " v))))))

(deftest bnm-like-exact-variants-counts-and-adapter
  (let [variants [:full :withheld-channel-ids :withheld-modality-anchors
                  :withheld-self-label :swapped-self-label
                  :swapped-action-efference :withheld-all-hints :shuffled-anchors]
        full (fx/bnm-like :full)
        full-state (:state full)
        exact-members {:region:0 #{:col:0 :col:1 :col:2 :col:3}
                       :region:1 #{:col:4 :col:5 :col:6 :col:7}
                       :region:2 #{:col:8 :col:9 :col:10 :col:11}}]
    (is (= 12 (count (:entities full))))
    (is (= 300 (count (:events full))))
    (is (= 10 (:supply-count full)))
    (is (= [29 58 87 116 145 174 203 232 261 290] (:supply-events full)))
    (is (= (vec (filter #(zero? (mod % 13)) (range 1 301)))
           (:channel-update-events full)))
    (is (= 23 (count (:channel-update-events full))))
    (testing "frozen series formula and stats"
      (doseq [[m0 cid] (map vector (range 6)
                             [:series-0 :series-1 :series-2
                              :series-3 :series-4 :series-5])]
        (let [mi m0
              vals (mapv (fn [t] (Math/sin (* 2.0 Math/PI (/ (+ t mi) 37.0))))
                         (range 1 301))
              st (get-in full [:series-stats cid])]
          (is (= 300 (:n st)))
          (is (< (Math/abs (- (:sum st) (reduce + 0.0 vals))) 1e-9))
          (is (< (Math/abs (- (:mean st) (/ (reduce + 0.0 vals) 300.0))) 1e-9))
          (is (< (Math/abs (- (:first st) (double (first vals)))) 1e-12))
          (is (< (Math/abs (- (:last st) (double (last vals)))) 1e-12))))
      (is (= {:n 300 :ones 10 :mean (/ 10.0 300.0)}
             (get (:stats full) :supply))))
    (doseq [v variants]
      (let [d (fx/bnm-like v)
            s (:state d)
            cols (:columns s)
            events (:events d)]
        (is (map? (input/validate-input (:input d))) (str "bnm input valid " v))
        (is (= 300 (count events)))
        (is (= 12 (count cols)) (str "bnm cols " v))
        (doseq [i (range 12)]
          (let [c (get cols (fx/col i))]
            (is (= (keyword (str "c" i)) (:atom c)) (str v " atom " i))
            (is (= (+ 4 (quot i 4)) (:birth-event c)) (str v " birth " i))))
        (is (= #{:region:0 :region:1 :region:2} (set (keys (:regions s)))))
        (is (= exact-members (reg-members s)) (str "bnm members " v))
        (is (every? #(<= (long (:birth-event %)) 140) (vals (:regions s))))
        (is (empty? (filter #(contains? #{:merge :split :death} (:kind %))
                            (:ledger s))))
        (is (empty? (structural-ledger-after s 140))
            (str "bnm no transitions after140 " v))
        (is (= (set (map fx/col (range 12))) (set (keys cols))))
        (is (every? #(some? (:region-id %)) (vals cols)))
        (testing (str "variant specifics " v)
          (case v
            :withheld-channel-ids
            (do
              (doseq [m (range 6)]
                (is (= (keyword (str "ch-" m))
                       (get (:channel-map d) (keyword (str "series-" m))))))
              (is (= :ch-6 (get (:channel-map d) :supply)))
              (doseq [ev events]
                (is (= #{:ch-0 :ch-1 :ch-2 :ch-3 :ch-4 :ch-5 :ch-6}
                       (set (keys (:channels ev)))))))
            :withheld-self-label
            (do (is (= s full-state))
                (is (nil? (:self-label d))))
            :swapped-self-label
            (do (is (= s full-state))
                (is (= :c1 (:self-label d))))
            :swapped-action-efference
            (do (is (= s full-state)))
            :shuffled-anchors
            (do (is (= s full-state))
                (is (not= (:coordinates full) (:coordinates d)))
                (is (= 12 (count (:coordinates d)))))
            :withheld-modality-anchors
            (do (is (= s full-state))
                (is (nil? (:coordinates d))))
            :withheld-all-hints
            (do (is (nil? (:coordinates d)))
                (is (every? #(not (contains? (:hints %) :groups)) events))
                (is (every? #(not (contains? (:hints %) :coordinates)) events)))
            :full
            (do (is (= :c0 (:self-label d)))
                (is (= 12 (count (:coordinates d))))
                (is (every? #(contains? (:hints %) :groups) events))))
        (doseq [ev events]
          (is (= 4 (count (:observations ev)))))
        (is (= s (:state (fx/bnm-like v)))))))))

(deftest network-like-exact-variants-flows-and-anomalies
  (let [variants [:full :withheld-protocol-labels :withheld-channel-ids
                  :withheld-modality-anchors :withheld-self-label
                  :swapped-self-label :swapped-action-efference
                  :withheld-all-hints :shuffled-anchors]
        full (fx/network-like :full)
        full-state (:state full)
        anomaly-set #{47 113 211 277}
        exact-members {:region:0 #{:col:0 :col:1 :col:2 :col:3}
                       :region:1 #{:col:4 :col:5 :col:6 :col:7}}]
    (is (= 1200 (:flow-count full)))
    (is (= 16 (:anomalous-records full)))
    (is (= [47 113 211 277] (:anomaly-events full)))
    (is (true? (:protocol-labels-in-input? full)))
    (is (= {:flow-size {:n 300 :sum 161550 :min 101 :max 991}
            :anomaly {:events 300 :records 4 :anomalous-records 16}}
           (:stats full)))
    (testing "full flow records exact formula and anomaly count"
      (is (= 300 (count (:events full))))
      (is (= 1200 (count (:flows full))))
      (let [anom (filterv :anomaly? (:flows full))
            anom-events (set (map :event-index anom))]
        (is (= 16 (count anom)))
        (is (= anomaly-set anom-events))
        (is (every? #(contains? anomaly-set (:event-index %)) anom)))
      (let [idx {:h0 0 :h1 1 :h2 2 :h3 3 :h4 4 :h5 5 :h6 6 :h7 7}]
        (doseq [ev (:events full)
                :let [t (:event-index ev)
                      g (mod (dec t) 2)
                      grp (nth (:groups full) g)]]
          (is (= 4 (count (:flows ev))))
          (is (= 4 (count (:flow-records ev))))
          (doseq [f (:flows ev)]
            (is (= (:event-index f) t))
            (is (= (:size f) (+ 100 (mod (* t 37) 900))))
            (is (= (:anomaly? f) (contains? anomaly-set t)))
            (is (= (:protocol f) (mod t 2)))
            (is (= (:source f) (nth grp (:record-index f))))
            (is (= (:destination f) (nth grp (mod (inc (:record-index f)) 4))))))))
    (doseq [v variants]
      (let [d (fx/network-like v)
            s (:state d)
            cols (:columns s)
            events (:events d)]
        (is (map? (input/validate-input (:input d))) (str "net input valid " v))
        (is (= 300 (count events)))
        (is (= 8 (count cols)) (str "net cols " v))
        (doseq [i (range 8)]
          (let [c (get cols (fx/col i))]
            (is (= (keyword (str "h" i)) (:atom c)) (str v " atom " i))
            (is (= (+ 3 (quot i 4)) (:birth-event c)) (str v " birth " i))))
        (is (= #{:region:0 :region:1} (set (keys (:regions s)))))
        (is (= exact-members (reg-members s)) (str "net members " v))
        (is (every? #(<= (long (:birth-event %)) 140) (vals (:regions s))))
        (is (empty? (filter #(contains? #{:merge :split :death} (:kind %))
                            (:ledger s))))
        (is (empty? (structural-ledger-after s 140))
            (str "net no transitions after140 " v))
        (is (= 1200 (:flow-count d)))
        (is (= 16 (:anomalous-records d)))
        (is (= [47 113 211 277] (:anomaly-events d)))
        (is (= anomaly-set (:anomaly-event-set d)))
        (is (= {:flow-size {:n 300 :sum 161550 :min 101 :max 991}
                :anomaly {:events 300 :records 4 :anomalous-records 16}}
               (:stats d)))
        (case v
          :withheld-protocol-labels
          (do
            (is (false? (:protocol-labels-present? d)))
            (is (false? (:protocol-labels-in-input? d)))
            (is (every? #(not (contains? (:flows %) :protocol)) events))
            (is (every? #(not (contains? (:flow-records %) :protocol)) events)))
          :withheld-channel-ids
          (do
            (is (= {:flow-size :ch-0 :anomaly :ch-1} (:channel-map d)))
            (doseq [ev events]
              (is (= #{:ch-0 :ch-1} (set (keys (:channels ev)))))))
          :withheld-self-label
          (do (is (= s full-state))
              (is (nil? (:self-label d))))
          :swapped-self-label
          (do (is (= s full-state))
              (is (= :h1 (:self-label d))))
          :swapped-action-efference
          (is (= s full-state))
          :shuffled-anchors
          (is (= s full-state))
          :withheld-modality-anchors
          (is (= s full-state))
          :withheld-all-hints
          (is (every? #(not (contains? (:hints %) :groups)) events))
          :full
          (do (is (= :h0 (:self-label d)))
              (is (true? (:protocol-labels-present? d)))
              (is (true? (:protocol-labels-in-input? d)))
              (is (every? #(contains? (:hints %) :groups) events))))
        (doseq [ev events]
          (is (= 4 (count (:observations ev)))))
        (is (= s (:state (fx/network-like v))))))))

(deftest repo-token-e3-exact-counts-order-digests
  (let [e3 (fx/tokenized-adapter)
        e3b (fx/tokenized-adapter)
        c (:counts e3)
        sources (edn/read-string (slurp "bench/fixtures/holon_567f563_src_holon.edn"))
        ds (ev/e3-dataset sources)
        original-ids (:ids ds)
        idx (into {} (map-indexed (fn [i id] [id i]) original-ids))
        tok (fn [id] (keyword (str "e3-t" (long (get idx id)))))]
    (is (= {:paths 43 :entities 681 :calls 1695 :held 313 :non-held 1382
            :groups 42 :hierarchy 42 :relations 1382 :events 1313 :walk 1313}
           c))
    (is (= 43 (count sources)))
    (is (= 681 (count original-ids)))
    (is (= 1695 (+ 313 1382)))
    (is (= 681 (count (:entities e3))))
    (is (= :e3-t0 (:id (first (:entities e3)))))
    (is (= :e3-t680 (:id (last (:entities e3)))))
    (doseq [[i en] (map-indexed vector (:entities e3))]
      (is (= (keyword (str "e3-t" i)) (:id en)))
      (is (= (:id en) (:token en))))
    (is (= 1382 (count (:relations e3))))
    (is (every? #(and (= 1.0 (double (:weight %)))
                      (re-matches #"e3-t[0-9]+" (name (:a %)))
                      (re-matches #"e3-t[0-9]+" (name (:b %))))
                (:relations e3)))
    (is (= 42 (count (:groups e3))))
    (is (= 42 (count (:hierarchy e3))))
    (is (= 1313 (count (:events e3))))
    (is (= 1313 (count (:walk-tokens e3))))
    (is (= (:first-walk-token e3) (tok (first (:walk ds)))))
    (is (= (:last-walk-token e3) (tok (last (:walk ds)))))
    (is (= (:first-walk-index e3) (get idx (first (:walk ds)))))
    (is (= (:last-walk-index e3) (get idx (last (:walk ds)))))
    (is (= (:walk-tokens e3) (mapv tok (:walk ds))))
    (is (= (:first-event-entity e3) (:first-walk-token e3)))
    (is (= (:last-event-entity e3) (:last-walk-token e3)))
    (is (true? (:first-last-match? e3)))
    (is (= :e3-t2 (:first-event-entity e3)))
    (is (= :e3-t672 (:last-event-entity e3)))
    (testing "events carry one opaque token observation, feature0, constant action/efference"
      (doseq [ev (:events e3)]
        (is (= 1 (count (:observations ev))))
        (is (= [0] (get-in ev [:observations 0 :features])))
        (is (= 1.0 (get-in ev [:observations 0 :value])))
        (is (= {:action :act-0 :efference :act-0} (:actions ev)))))
    (testing "exact counts/order/digest repeated deterministic"
      (is (= (:input e3) (:input e3b)))
      (is (= (:digest e3) (:digest e3b)))
      (is (= (:events-digest e3) (schema/digest (:events e3))))
      (is (= (:relations-digest e3) (schema/digest (:relations e3))))
      (is (= (:groups-digest e3) (schema/digest (:groups e3))))
      (is (= (:hierarchy-digest e3) (schema/digest (:hierarchy e3))))
      (is (= 64 (count (:digest e3))))
      (is (= (schema/digest (:input e3)) (:input-digest e3)))
      (is (= (:input-digest e3) (:digest e3b))))
    (testing "engine receives opaque tokens, no repo names"
      (let [enc (schema/canonical-edn (:input e3))]
        (is (not (re-find #"holon|src/|\.clj|567f563" enc)))
        (doseq [ev (:events e3)]
          (let [id (get-in ev [:observations 0 :entity-id])]
            (is (re-matches #"e3-t[0-9]+" (name id)))))))
    (testing "generic input contract validates"
      (is (map? (input/validate-input (:input e3)))))
    (testing "shared variants"
      (doseq [v [:withheld-self-label :swapped-self-label
                 :swapped-action-efference :withheld-all-hints :withheld-hints]]
        (let [dv (fx/tokenized-adapter v)
              cv (:counts dv)]
          (is (= c cv) (str "e3 counts " v))
          (is (= 1313 (count (:events dv))))
          (is (= 681 (count (:entities dv))))
          (is (= (:events e3) (:events dv)) (str "e3 events equal " v)))
        (let [dv (fx/tokenized-adapter v)]
          (case v
            :withheld-self-label
            (do (is (nil? (:self-label dv)))
                (is (not-any? #(contains? % :self-label?) (:entities dv))))
            :swapped-self-label
            (do (is (= :e3-t1 (:self-label dv)))
                (let [ls (filterv #(:self-label? %) (:entities dv))]
                  (is (= 1 (count ls)))
                  (is (= :e3-t1 (:id (first ls))))))
            :swapped-action-efference
            (is (= (:input e3) (:input dv)))
            (:withheld-all-hints :withheld-hints)
            (do (is (= [] (get-in dv [:input :hints :relations])))
                (is (= [] (get-in dv [:input :hints :groups])))
                (is (= [] (get-in dv [:input :hints :hierarchy]))))))))))

(deftest direct-parity-seed405-controls-and-parity-exact
  (let [base (fx/direct-parity :full-hints)
        blocks [[:col:0 :col:1 :col:2 :col:3]
                [:col:4 :col:5 :col:6 :col:7]
                [:col:8 :col:9 :col:10 :col:11]]
        ordered-blocks (vec (sort-by (fn [b] (mapv pr-str (ids/sorted-ids b))) blocks))
        expected-ref (into {} (map-indexed (fn [i b] [(ids/region-id i) (set b)])
                                           ordered-blocks))
        expected-vecs (into {} (map-indexed (fn [i b] [(ids/region-id i) (ids/sorted-ids b)])
                                            ordered-blocks))]
    (is (= expected-ref (:reference base)))
    (is (= expected-vecs (:reference-vectors base)))
    (is (= expected-ref (:engine-members base)))
    (is (true? (:parity? base)))
    (is (= 66 (count (:edges base))))
    (is (= 18 (count (for [[pair e] (:edge-map base) :when (:active? e)] pair))))
    (is (= 48 (count (for [[pair e] (:edge-map base) :when (not (:active? e))] pair))))
    (is (= 18 (count (for [[pair e] (:edge-map base)
                           :when (and (:active? e)
                                      (= (quot (parse-long (subs (name (first pair)) 4)) 4)
                                         (quot (parse-long (subs (name (second pair)) 4)) 4)))]
                       pair)))
        "internal active pairs within three size-4 blocks")
    (let [s0 (first (:states base))
          s50 (:s50 base)
          s100 (:s100 base)]
      (is (empty? (:regions s0)))
      (is (= expected-ref (reg-members s50)))
      (is (= expected-ref (reg-members s100)))
      (is (= 50 (get-in s50 [:regions :region:0 :birth-event])))
      (is (= 50 (get-in s50 [:regions :region:1 :birth-event])))
      (is (= 50 (get-in s50 [:regions :region:2 :birth-event])))
      (is (= 1 (:region-map-epoch s50) (:output-epoch s50)))
      (is (= 1 (:region-map-epoch s100) (:output-epoch s100)))
      (is (empty? (filter #(= :merge (:kind %)) (:ledger s100))))
      (is (empty? (filter #(= :split (:kind %)) (:ledger s100))))
      (is (empty? (filter #(> (long (:tx-id % 0)) 50) (:ledger s100))))
      (is (approx= 0.761726228786
                   (aff/mean-active-affinity (:affinity s50)
                                             [:col:0 :col:1 :col:2 :col:3] 50)))
      (is (approx= 0.724558275967
                   (aff/effective-a (aff/edge (:affinity s100) :col:0 :col:1) 100)))
      (is (approx= 0.090569784496
                   (aff/effective-a (aff/edge (:affinity s100) :col:0 :col:4) 100))))
    (testing "controls full-hints/withheld-all-hints/shuffled-anchors same exact parity"
      (doseq [v [:full-hints :withheld-all-hints :shuffled-anchors]]
        (let [dp (fx/direct-parity v)
              s50 (:s50 dp)
              s100 (:s100 dp)]
          (is (true? (:parity? dp)) (str "parity " v))
          (is (= expected-ref (:engine-members dp)) (str "members " v))
          (is (= expected-ref (reg-members s50)) (str "s50 " v))
          (is (= expected-ref (reg-members s100)) (str "s100 " v))
          (is (= (:reference base) (:reference dp)))
          (is (= (:states base) (:states dp)) (str "same fixed graph states " v))
          (is (= 66 (count (:edges dp)))))))))

(deftest stationary-input-zero-churn-and-direct-partition
  (let [{:keys [state s200 atoms groups events ledger-count ledger-after-200]}
        (fx/stationary-input)
        expected-members {:region:0 #{:col:0 :col:1 :col:2 :col:3}
                          :region:1 #{:col:4 :col:5 :col:6 :col:7}}]
    (is (= [:a0 :a1 :a2 :a3 :a4 :a5 :a6 :a7] atoms))
    (is (= [[:a0 :a1 :a2 :a3] [:a4 :a5 :a6 :a7]] groups))
    (is (= 1000 (count events)))
    (is (= 14 ledger-count))
    (is (= [] ledger-after-200))
    (is (= 8 (count (:columns state))))
    (doseq [i (range 4)]
      (is (= (keyword (str "a" (+ 4 i))) (get-in state [:columns (fx/col i) :atom])))
      (is (= 3 (get-in state [:columns (fx/col i) :birth-event])))
      (is (= (keyword (str "a" i)) (get-in state [:columns (fx/col (+ 4 i)) :atom])))
      (is (= 4 (get-in state [:columns (fx/col (+ 4 i)) :birth-event]))))
    (is (= #{:region:0 :region:1} (set (keys (:regions state)))))
    (is (= expected-members (reg-members state)))
    (is (= #{:a4 :a5 :a6 :a7}
           (set (map #(get-in state [:columns % :atom])
                     (get-in state [:regions :region:0 :members])))))
    (is (= #{:a0 :a1 :a2 :a3}
           (set (map #(get-in state [:columns % :atom])
                     (get-in state [:regions :region:1 :members])))))
    (let [b0 (get-in state [:regions :region:0 :birth-event])
          b1 (get-in state [:regions :region:1 :birth-event])]
      (is (<= (long b0) 140))
      (is (<= (long b1) 140))
      (is (<= (long b0) (long b1))))
    (testing "zero churn after event200, identity persistence1.0"
      (is (= (set (keys (:columns s200))) (set (keys (:columns state)))))
      (is (= (set (keys (:regions s200))) (set (keys (:regions state)))))
      (is (= (reg-members s200) (reg-members state)))
      (doseq [[cid c] (:columns s200)]
        (let [c2 (get-in state [:columns cid])]
          (is (= (:atom c) (:atom c2)))
          (is (= (:birth-event c) (:birth-event c2)))
          (is (= (:region-id c) (:region-id c2)))))
      (doseq [[rid r] (:regions s200)]
        (let [r2 (get-in state [:regions rid])]
          (is (= (:members r) (:members r2)))
          (is (= (:birth-event r) (:birth-event r2)))
          (is (= (:meta-slot r) (:meta-slot r2)))
          (is (= (:placement r) (:placement r2)))))
      (is (= (:region-map-epoch s200) (:region-map-epoch state)))
      (is (= (:output-epoch s200) (:output-epoch state)))
      (is (= (:codespace s200) (:codespace state)))
      (is (= (:ledger s200) (:ledger state))))
    (testing "direct affinity reference partition exact member/ID match"
      (let [cols (mapv fx/col (range 8))
            comps (aff/active-edge-components (:affinity state) cols)
            ref (into {} (map-indexed (fn [i c] [(ids/region-id i) (set c)]) comps))]
        (is (= [[:col:0 :col:1 :col:2 :col:3]
                [:col:4 :col:5 :col:6 :col:7]] comps))
        (is (= expected-members ref))
        (is (= ref (reg-members state)))
        (is (= #{#{:a4 :a5 :a6 :a7} #{:a0 :a1 :a2 :a3}}
               (set (map #(set (map (fn [c] (get-in state [:columns c :atom])) %))
                         (vals ref)))))))
    (testing "same-seed rerun bit-identical"
      (let [again (fx/stationary-input)]
        (is (= state (:state again)))
        (is (= (enc state) (enc (:state again))))))))

(deftest doom-and-bnm-adapter-exact-hints-and-channel-events
  (testing "doom grid coordinates and group hints exact; hint schedule identical to coactivity"
    (let [full (fx/doom-like :full)
          evs (:events full)
          coords (:coordinates full)
          expected-coords (into {} (for [i (range 16)]
                                     [(keyword (str "e" i)) [(mod i 4) (quot i 4)]]))]
      (is (= expected-coords coords))
      (is (= expected-coords (get-in evs [0 :hints :coordinates])))
      (doseq [[i grp] (map-indexed vector (:groups full))
              :let [g-keyword (keyword (str "e" i))]]
        (is (= 4 (count grp)))
        (is (every? #(contains? coords %) grp) (str "coord hints group " g-keyword)))
      (doseq [ev evs]
        (is (contains? (:hints ev) :groups))
        (is (contains? (:hints ev) :coordinates))
        (is (= 4 (count (get-in ev [:hints :groups])))))
      (is (= (:state full) (:state (fx/doom-like :withheld-all-hints))))
      (is (= (:state full) (:state (fx/doom-like :withheld-modality-anchors))))
      (is (= (:state full) (:state (fx/doom-like :shuffled-anchors))))
      (is (not= coords (:coordinates (fx/doom-like :shuffled-anchors))))))
  (testing "bnm macro-regions evaluation-only, channel values and t mod13 records exact"
    (let [full (fx/bnm-like :full)
          evs (:events full)
          series-keys (mapv #(keyword (str "series-" %)) (range 6))
          expected-macro [[:c0 :c1 :c2 :c3 :c4 :c5 :c6 :c7]
                          [:c8 :c9 :c10 :c11]]]
      (is (= expected-macro (:macro-regions full)))
      (is (= expected-macro (get-in full [:evaluation-meta :macro-regions])))
      (is (= [[:c0 :c1 :c2 :c3] [:c4 :c5 :c6 :c7] [:c8 :c9 :c10 :c11]]
             (:groups full)))
      (doseq [ev evs
              :let [t (:event-index ev)]]
        (is (= 7 (count (:channels ev))))
        (is (= (set (conj (vec series-keys) :supply)) (set (keys (:channels ev)))))
        (is (= (if (zero? (mod t 29)) 1 0) (get-in ev [:channels :supply])))
        (is (= 4 (count (:observations ev))))
        (if (zero? (mod t 13))
          (do
            (is (= 6 (count (:channel-events ev))))
            (is (= (set series-keys) (set (map :channel-id (:channel-events ev)))))
            (doseq [ce (:channel-events ev)
                    :let [m (parse-long (subs (name (:channel-id ce)) 7))]]
              (is (< (Math/abs (- (double (:outcome ce))
                                  (Math/sin (* 2.0 Math/PI (/ (+ t m) 37.0)))))
                     1e-12))))
          (is (empty? (:channel-events ev)))))
      (is (= {:n 300 :ones 10 :mean (/ 10.0 300.0)} (get (:stats full) :supply))))))

(deftest e3-self-label-variants-engine-input-and-digests
  (let [full (fx/tokenized-adapter :full)
        withheld (fx/tokenized-adapter :withheld-self-label)
        swapped (fx/tokenized-adapter :swapped-self-label)
        swapped-ae (fx/tokenized-adapter :swapped-action-efference)
        no-hints (fx/tokenized-adapter :withheld-all-hints)
        strip-label (fn [e] (dissoc e :self-label?))]
    (is (= "37195766d79a60b3566fad10d759fe31781d572e55dbe3d82ad9bdc0200bedc1"
           (:digest full)))
    (is (= "4b38f023bfc387e726323fe65c3d688a4dbaa5b0a62c56cf346f5cfa232c49f8"
           (:walk-digest full)))
    (is (= "0eab896e790497e5f99e8c3dd50172fbff3050dabfd99eb5c072eb8789db2dae"
           (:relations-digest full)))
    (is (= "37195766d79a60b3566fad10d759fe31781d572e55dbe3d82ad9bdc0200bedc1"
           (:input-digest full)))
    (is (= (:digest full) (:digest (fx/tokenized-adapter :full))))
    (testing "self-label variants only change evaluation metadata"
      (is (= (mapv strip-label (:entities full))
             (mapv strip-label (:entities withheld))
             (mapv strip-label (:entities swapped))))
      (is (= (:events full) (:events withheld) (:events swapped) (:events swapped-ae)))
      (is (= (:input full) (:input swapped-ae)))
      (is (= (:events full) (:events no-hints)))
      (is (= [] (get-in no-hints [:input :hints :relations])))
      (is (= [] (get-in no-hints [:input :hints :groups])))
      (is (= [] (get-in no-hints [:input :hints :hierarchy])))
      (is (= (:digest full) (schema/digest (:input full))))
      (doseq [d [withheld swapped swapped-ae]]
        (is (= 681 (count (:entities d))))
        (is (= 1313 (count (:events d))))))))
