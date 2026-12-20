(ns holon.architecture-eow6-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.spatial-pooler :as sp]
            [holon.sensory :as sensory]
            [holon.sensory.visual :as visual]))

(defn- frame [width height channels f]
  (vec (mapcat (fn [idx]
                 (let [[x y] [(mod idx width) (quot idx width)]]
                   (f x y)))
               (range (* width height)))))

(defn- observe [spec input]
  (sensory/observe (sensory/open spec) input))

(deftest visual-static-change-blocks-are-quiet-and-thresholded
  (let [spec (visual/adapter {:id :cam :width 4 :height 4 :channels 2
                              :grid [2 2] :buckets 4 :active-bits 2
                              :event-threshold 0.5})
        static (frame 4 4 2 (fn [_ _] [0.2 0.7]))
        [_ o1] (observe spec static)
        [inst2 o2] (observe spec static)
        moved (frame 4 4 2 (fn [x y]
                             (if (and (< x 2) (< y 2))
                               [0.2 0.7]
                               [0.9 0.1])))
        [_ o3] (sensory/observe (sensory/open spec) static)
        [_ o4] (let [i1 (sensory/open spec)
                     [i2 _] (sensory/observe i1 static)]
                 (sensory/observe i2 moved))
        small-spec (assoc-in spec [:describe :change-threshold] 0.3)
        high (visual/adapter {:id :cam :width 4 :height 4 :channels 1
                              :grid [1 1] :buckets 4 :active-bits 2
                              :change-threshold 0.3})
        small-change (vec (repeat 16 0.2))
        big-change (vec (concat (repeat 8 0.9) (repeat 8 0.2)))
        [_ high-o1] (observe high small-change)
        [_ high-o2] (let [i1 (sensory/open high)
                          [i2 _] (sensory/observe i1 small-change)]
                      (sensory/observe i2 (vec (repeat 16 0.25))))
        [_ high-o3] (let [i1 (sensory/open high)
                          [i2 _] (sensory/observe i1 small-change)]
                      (sensory/observe i2 big-change))]
    (testing "first/static frames emit no change bits"
      (is (empty? (vec (get-in o1 [:blocks :tile-change :sdr]))))
      (is (empty? (vec (get-in o2 [:blocks :tile-change :sdr]))))
      (is (empty? (vec (get-in o1 [:blocks :channel-0-change :sdr]))))
      (is (empty? (vec (get-in o1 [:blocks :channel-1-change :sdr]))))
      (is (empty? (vec (get-in o2 [:blocks :channel-0-change :sdr]))))
      (is (every? zero? (:change (:decoded (sensory/decode (sensory/open spec) o2)))))
      (is (empty? (:events o1)))
      (is (empty? (:events o2))))
    (testing "moving tiles emit change bits and events"
      (is (seq (vec (get-in o4 [:blocks :tile-change :sdr]))))
      (is (some #(= :motion (:kind %)) (:events o4)))
      (is (pos? (double (get-in o4 [:scalars :max-change]))))
      (is (seq (vec (get-in o4 [:blocks :channel-0-change :sdr])))))
    (testing "change-threshold filters small changes"
      (is (empty? (vec (get-in high-o2 [:blocks :tile-change :sdr])))
          "0.05 change stays below threshold 0.3")
      (is (seq (vec (get-in high-o3 [:blocks :tile-change :sdr])))
          "large tile change passes threshold 0.3"))
    (testing "validation"
      (is (thrown? Exception
                   (visual/adapter {:width 4 :height 4 :change-threshold 1.5})))
      (is (thrown? Exception
                   (visual/adapter {:width 4 :height 4 :change-threshold -0.1}))))))

(deftest observation-flat-sdr-uses-disjoint-block-width-offsets
  (let [obs (sensory/canonical-observation
             {:blocks {:a {:modality :visual :width 4 :sdr [1 3]}
                       :b {:modality :visual :width 2 :sdr [1]}
                       :c {:modality :network :width 5 :sdr [0 4]}}}
             :custom 1)
        flat (sensory/observation->flat-sdr obs)]
    (is (= {:a 0 :b 4 :c 6} (:offsets flat)))
    (is (= 11 (:width flat)))
    (is (= [1 3 5 6 10] (vec (:bits flat))))
    (is (= (reduce + (map #(get-in obs [:blocks % :width]) (:block-order obs)))
           (:width flat)))))

(defn- proximal-synapse-counts [p]
  (let [sg (:proximal-sg p)
        ssc (:seg-syn-count sg)]
    (vec (for [i (range (long (:n-columns p)))]
           (long (aget ^longs ssc i))))))

(deftest spatial-pooler-initial-synapses-obey-max-synapse-count
  (testing "large input global init is capped by max-synapse-count"
    (let [p (sp/make-sp {:column-dimensions [8] :input-size 4096
                         :ff-potential-radius 1.0 :ff-init-frac 0.25
                         :proximal {:max-synapse-count 300
                                    :stimulus-threshold 2
                                    :learn-threshold 7
                                    :new-synapse-count 12}})
          counts (proximal-synapse-counts p)]
      (is (= [300] (vec (distinct counts)))
          (str "initial counts should cap at 300, got " (vec (distinct counts))))
      (is (every? #(<= 0 (long %) 4095) (first (val (first (:proximal-sg p))))))))
  (testing "cap does not force growth beyond ff-init-frac"
    (let [p (sp/make-sp {:column-dimensions [4] :input-size 4096
                         :ff-potential-radius 1.0 :ff-init-frac 0.01
                         :proximal {:max-synapse-count 300}})
          expect (long (Math/round (* 0.01 4096.0)))]
      (is (= [expect] (vec (distinct (proximal-synapse-counts p)))))))
  (testing "local potential pool respects the same cap"
    (let [p (sp/make-sp {:column-dimensions [4] :input-size 2000
                         :ff-potential-radius 0.5 :ff-init-frac 0.5
                         :proximal {:max-synapse-count 50}})]
      (is (every? #(= 50 (long %)) (proximal-synapse-counts p))
          (str "local counts " (proximal-synapse-counts p)))))
  (testing "existing small pools keep ff-init-frac counts"
    (let [p (sp/make-sp {:column-dimensions [4] :input-size 200
                         :ff-potential-radius 1.0 :ff-init-frac 0.5})]
      (is (= [100] (vec (distinct (proximal-synapse-counts p))))))))
