(ns doom.scenarios
  "Load committed scenario configs from demos/doom/scenarios, attach a
  SHA-256 config hash for trial logs, and expand seed/episode defaults."
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]))

(defn scenario-file
  "Locate scenarios/<id>.edn relative to the repo root or the demo dir."
  [id]
  (let [rel (str (name id) ".edn")
        candidates [(io/file "demos/doom/scenarios" rel)
                    (io/file "scenarios" rel)
                    (io/file "../../scenarios" rel)]]
    (first (filter #(.exists ^java.io.File %) candidates))))

(defn scenario-path [id]
  (if-let [f (scenario-file id)]
    (str f)
    (str "demos/doom/scenarios/" (name id) ".edn")))

(defn config-hash
  "Deterministic 32-bit FNV-1a content hash of a config string, as hex."
  [s]
  (let [bytes (.getBytes ^String s "UTF-8")
        h (reduce (fn [h b]
                    (let [x (bit-xor (long h) (bit-and (long b) 0xff))]
                      (bit-and (mod (* x 16777619) 4294967296) 0xffffffff)))
                  2166136261 bytes)]
    (format "fnv1a32-%08x" (bit-and (long h) 0xffffffff))))

(defn load-scenario [id]
  (let [f (scenario-file id)]
    (when-not (and f (.exists ^java.io.File f))
      (throw (ex-info "unknown doom scenario" {:id id :path (scenario-path id)})))
    (let [text (slurp f)
          s (edn/read-string text)
          h (config-hash text)]
      (merge {:id (keyword id)
              :seeds [1 2 3 4 5]
              :episodes 1
              :frame-skip 4
              :max-steps 200
              :action-groups [:turn :fire]
              :needs []
              :attention nil
              :policy {}
              :critic {}
              :credit {}
              :screen-width 320
              :screen-height 240
              :distance-thresholds [30.0 16.0]
              :sector-threshold 0.15}
             s
             {:config-hash h
              :config-file (str f)}))))

(defn all-scenarios []
  (mapv load-scenario [:basic :health_gathering :defend_the_center]))

(defn pixel-scenarios []
  (mapv load-scenario [:basic_pixels]))
