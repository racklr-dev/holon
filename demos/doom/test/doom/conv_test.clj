(ns doom.conv-test
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.set :as set]
            [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [doom.agent :as agent]
            [doom.classify :as classify]
            [doom.conv :as conv]
            [doom.scenarios :as sc]
            [doom.test-util :as tu]))

(def grid-rows 40)
(def grid-cols 30)

(defn- grid [f]
  (vec (for [r (range grid-rows) c (range grid-cols)]
         (long (f r c)))))

(defn- uniform-grid [v]
  (grid (fn [_ _] v)))

(defn- blob-grid
  "Uniform background with a (2h+1)x(2w+1) bright blob centered at (cr,cc)."
  ([cr cc] (blob-grid cr cc 1 1 255))
  ([cr cc hr hc v]
   (grid (fn [r c]
           (if (and (<= (- cr hr) r (+ cr hr))
                    (<= (- cc hc) c (+ cc hc)))
             v 0)))))

(defn- make-grid [f]
  (grid f))

(defn- conv-items [res]
  (:items res))

(defn- items-by-class [items cls]
  (filter #(= cls (:class %)) (vals items)))

(deftest pixel-code-layout
  (testing "12 sorted distinct bits: class 0-31, sector 32-43, band 44-59"
    (let [c (conv/pixel-code :dog-medium 2 0)
          cv (vec c)]
      (is (= 12 (count cv)))
      (is (= cv (vec (sort (distinct cv)))))
      (is (every? #(<= 0 % 255) cv))
      (is (= (set (range 4 8)) (set (filter #(< % 32) cv)))
          "dog-medium is class index 1 -> class bits 4..7")
      (is (= (set (range 40 44)) (set (filter #(and (>= % 32) (< % 44)) cv)))
          "sector 2 -> 32+2*4..+3")
      (is (= (set (range 44 48)) (set (filter #(>= % 44) cv)))
          "band 0 -> 44..47")))
  (testing "items overlap by class, sector or band attributes"
    (let [a (conv/pixel-code :dog-small 0 0)
          b (conv/pixel-code :dog-small 1 1)
          c (conv/pixel-code :dog-medium 0 1)
          d (conv/pixel-code :dog-medium 1 0)]
      (is (= 4 (count (set/intersection (set a) (set b))))
          "same class shares class bits")
      (is (= 4 (count (set/intersection (set a) (set c))))
          "same sector shares sector bits")
      (is (= 4 (count (set/intersection (set a) (set d))))
          "same band shares band bits"))))

(deftest synthetic-grid-conv-encoder
  (testing "bright blob right-near -> dog items at sector right/band near, +bearing, threat 1, prox 1"
    (let [g (blob-grid 30 22)
          res (conv/encode-grid g nil {:encoder :conv})
          items (:items res)
          targets (:targets res)
          dogm (get items :conv-dog-medium-s2-b0)]
      (is (contains? items :conv-dog-medium-s2-b0) (str (keys items)))
      (is (contains? items :conv-dog-small-s2-b0) (str (keys items)))
      (is (some? dogm))
      (is (>= (double (:value dogm)) 0.999))
      (is (= :right (:sector dogm)))
      (is (= 0 (:band dogm)))
      (is (= :conv (:category dogm)))
      (is (= 1 (:threat targets)))
      (is (> (double (:enemy-bearing targets)) 0.5))
      (is (<= (Math/abs (- (double (:enemy-bearing targets)) (/ 8.0 13.0))) 1e-6))
      (is (> (double (:enemy-prox targets)) 0.99))))
  (testing "bright blob left-far -> left/band far, negative bearing, prox 0"
    (let [g (blob-grid 4 4)
          res (conv/encode-grid g nil {:encoder :conv})
          items (:items res)
          targets (:targets res)]
      (is (contains? items :conv-dog-medium-s0-b3) (str (keys items)))
      (is (= 1 (:threat targets)))
      (is (< (double (:enemy-bearing targets)) -0.5))
      (is (< (double (:enemy-prox targets)) 0.01))))
  (testing "uniform frame -> no items, threat 0, prox 0"
    (let [res (conv/encode-grid (uniform-grid 128) nil {:encoder :conv})]
      (is (empty? (:items res)))
      (is (= 0 (:threat (:targets res))))
      (is (= 0.0 (double (:enemy-prox (:targets res)))))
      (is (= 0.0 (double (:enemy-bearing (:targets res)))))))
  (testing "moving blob -> motion kernel fires and motion item encoded"
    (let [prev (blob-grid 4 4)
          cur (blob-grid 4 10)
          res (conv/encode-grid cur prev {:encoder :conv})
          motion-map (nth (:raw-maps res) 7)]
      (is (some #(> (double %) 0.0) motion-map))
      (is (some #(str/includes? (name %) "-motion-") (keys (:items res)))
          (str (keys (:items res))))))
  (testing "threshold and top-2 per kernel"
    (let [g (make-grid (fn [r c]
                         (cond
                           (and (<= 3 r 5) (<= 3 c 5)) 255   ; top-left far
                           (and (<= 19 r 21) (<= 19 c 21)) 120 ; center-right mid
                           (and (<= 33 r 35) (<= 3 c 5)) 30   ; bottom-left weak
                           :else 0)))
          items (:items (conv/encode-grid g nil {:encoder :conv}))
          dogm (items-by-class items :dog-medium)]
      (doseq [ci (range 8)]
        (is (<= (count (items-by-class items (nth conv/classes ci))) 2)
            (str "top-2 per kernel class " (nth conv/classes ci))))
      (is (every? #(>= (double (:value %)) 0.25) (vals items)))
      (is (= 2 (count dogm)))
      (is (contains? (set (map :band dogm)) 3) "top-left blob far band selected")
      (is (contains? (set (map :band dogm)) 1) "mid-intensity blob selected")
      (is (not-any? #(= 0 (:band %)) dogm)
          "weak bucket (<0.25 normalized) not selected and no aggregate band 0"))))

(deftest weight-sharing-translation
  (let [pattern (fn [r0 c0]
                  (make-grid (fn [r c]
                               (if (and (<= 4 (- r r0) 8)
                                        (<= 4 (- c c0) 8))
                                 255 0))))
        a (conv/encode-grid (pattern 0 0) nil {:encoder :conv})
        b (conv/encode-grid (pattern 2 2) nil {:encoder :conv})]
    (doseq [ci (range 8)]
      (let [ma (nth (:raw-maps a) ci)
            mb (nth (:raw-maps b) ci)
            va (nth ma (+ (* 2 conv/map-cols) 2))
            vb (nth mb (+ (* 3 conv/map-cols) 3))]
        (is (< (Math/abs (- (double va) (double vb))) 1e-9)
            (str "kernel " ci " response translates with input (up to stride cell)"))))))

(defn- plain-encode [res]
  (update res :items
          (fn [items]
            (into {} (for [[k it] items]
                       [k (update it :code vec)])))))

(deftest determinism-and-e3-matching
  (testing "E2/RP/NP deterministic repeated calls; RP kernels deterministic"
    (let [g (blob-grid 30 22)
          e2a (plain-encode (conv/encode-grid g nil {:encoder :conv}))
          e2b (plain-encode (conv/encode-grid g nil {:encoder :conv}))
          rp1 (plain-encode (conv/encode-grid g nil {:encoder :randproj}))
          rp2 (plain-encode (conv/encode-grid g nil {:encoder :randproj}))
          np1 (plain-encode (conv/encode-grid g nil {:encoder :nopool}))
          np2 (plain-encode (conv/encode-grid g nil {:encoder :nopool}))]
      (is (= e2a e2b))
      (is (= rp1 rp2))
      (is (= np1 np2))
      (is (= (conv/gaussian-kernels) (conv/gaussian-kernels)))
      (is (= 8 (count (conv/gaussian-kernels))))
      (is (= 25 (count (first (conv/gaussian-kernels)))))))
  (testing "E3 item-count and active-code-bit aggregates within +/-10% of E2 on recorded grid frames"
    (let [states (tu/fixture-states "pixels_grid_states.jsonl")
          frames (mapv :grid states)
          run (fn [encoder]
                (loop [xs frames prev nil items 0 bits 0]
                  (if-let [g (first xs)]
                    (let [res (conv/encode-grid g prev {:encoder encoder})
                          its (vals (:items res))
                          itcount (count its)
                          bitcount (reduce + 0 (map #(count (:code %)) its))]
                      (recur (rest xs) g (+ items itcount) (+ bits bitcount)))
                    {:items items :bits bits})))
          e2 (run :conv)
          e3 (run :randproj)
          within (fn [a b]
                   (or (and (zero? a) (zero? b))
                       (<= (Math/abs (- (double a) (double b)))
                           (* 0.10 (double (max a b))))))]
      (is (pos? (:items e2)))
      (is (within (:items e2) (:items e3))
          (str "E2 items " e2 " vs E3 " e3))
      (is (within (:bits e2) (:bits e3))
          (str "E2 bits " e2 " vs E3 " e3)))))

(deftest e4-nopool-code-and-items
  (testing "no-pool code: class bits 0-31 + 8-bit cell index at 60-67"
    (let [c (conv/nopool-code :dog-medium 3 4)
          cv (vec c)
          idx (+ (* 3 conv/map-cols) 4)]
      (is (= cv (vec (sort (distinct cv)))))
      (is (every? #(<= 0 % 255) cv))
      (is (= (set (range 4 8)) (set (filter #(< % 32) cv))))
      (is (= (set (map #(+ 60 %) (filter #(pos? (bit-and idx (bit-shift-left 1 %))) (range 8))))
             (set (filter #(>= % 60) cv))))))
  (testing "E4 encoder uses exact 18x13 cells, top-2 per kernel, keys include r/c"
    (let [g (blob-grid 30 22)
          res (conv/encode-grid g nil {:encoder :nopool})
          items (:items res)]
      (is (seq items))
      (is (every? #(str/starts-with? (name %) "nopool-") (keys items)))
      (is (every? #(= :conv (:category %)) (vals items)))
      (doseq [ci (range 8)]
        (is (<= (count (items-by-class items (nth conv/classes ci))) 2)))
      (is (some #(and (= :dog-medium (:class %)) (= 14 (:row %)) (= 10 (:col %)))
                (vals items))
          (str (keys items))))))

(deftest pixels-grid-fixture-shape
  (let [states (tu/fixture-states "pixels_grid_states.jsonl")]
    (is (>= (count states) 2))
    (doseq [s states]
      (is (= 1200 (count (:grid s))))
      (is (= 48 (count (:tiles s))))
      (is (every? #(and (number? %) (<= 0 (long %) 255)) (:grid s))))))

(deftest feature-width-and-scenario-hashes
  (is (= 627 (:n (agent/make-space))))
  (let [expected {:basic "fnv1a32-5b25066f"
                  :basic_pixels "fnv1a32-f5a3d495"
                  :basic_pixels_conv "fnv1a32-84417dce"
                  :basic_pixels_randproj "fnv1a32-9f8b9132"
                  :basic_pixels_nopool "fnv1a32-a1f87448"
                  :health_gathering "fnv1a32-e3db6126"
                  :defend_the_center "fnv1a32-42f1f773"}]
    (doseq [[id h] expected]
      (is (= h (:config-hash (sc/load-scenario id))) (str id))))
  (doseq [[id enc] [[:basic_pixels_conv :conv]
                    [:basic_pixels_randproj :randproj]
                    [:basic_pixels_nopool :nopool]]]
    (let [s (sc/load-scenario id)]
      (is (= enc (:pixel-encoder s)))
      (is (= [40 30] (:pixels-grid s)))
      (is (= :shaped-only (:reward-mode s)))
      (is (= 627 (:n (agent/make-space)))))))

(deftest structured-scenarios-bit-identical
  (let [golden (edn/read-string (slurp (tu/fixture-file "structured_observe_golden.edn")))
        space (agent/make-space)
        plain-item (fn [it]
                     {:code (vec (:code it)) :category (:category it)
                      :sector (:sector it) :distance (:distance it)
                      :salience (:salience it) :novelty (:novelty it)})
        obs-plain (fn [obs]
                    {:items (into {} (for [[k v] (:items obs)]
                                       [k (plain-item v)]))
                     :scalars (:scalars obs)
                     :need-values (:need-values obs)
                     :phase (:phase obs)
                     :targets (:targets obs)
                     :events (vec (sort (:events obs)))
                     :feature-vector (vec (agent/feature-vector space obs))})
        specs {:basic "basic_states.jsonl"
               :health_gathering "health_states.jsonl"
               :defend_the_center "defend_states.jsonl"}]
    (doseq [[sid fname] specs]
      (let [cfg (sc/load-scenario sid)
            got (vec (loop [states (tu/fixture-states fname) prev nil acc []]
                       (if-let [raw (first states)]
                         (let [obs (classify/observe raw cfg prev)]
                           (recur (rest states)
                                  (classify/record-observation obs)
                                  (conj acc (obs-plain obs))))
                         acc)))]
        (is (= (get golden sid) got)
            (str sid " structured observations/features changed"))))))
