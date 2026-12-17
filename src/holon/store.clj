(ns holon.store
  "Keeping a model somewhere: a database, a file, memory.

  Follows the pattern of bayesian-news-model's bnm.store. A model is stored
  as a few named parts of plain data and one row per node:

    {:id \"UKR\" :level 1 :links \"{:parents [...]}\" :data <bytes>}

  where :links is EDN (the node's place in the structure and its sources)
  and :data is the node's learned arrays, packed by `encode-arrays`. A host
  maps this onto two tables (parts by name, nodes by id) and implements
  `ModelStore` over them:

    (read-part store :header)  ; one part of plain EDN data, or nil
    (read-nodes store ids)     ; rows for ids, or all rows when ids is nil
    (node-ids store)           ; every stored id
    (write! store parts rows deleted) ; one transaction

  `memory-store` is for tests, `file-store` a single binary file for shipping
  a trained model, and holon.store.sqlite the live SQLite host."
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]))

(set! *unchecked-math* true)

(def format-version 1)

(defprotocol ModelStore
  (read-part [store part] "The stored value of `part`, or nil.")
  (read-nodes [store ids] "The rows with ids in `ids`, or every row when nil.")
  (node-ids [store] "The ids of every stored node.")
  (write! [store parts rows deleted]
    "In one transaction: replaces each part in the map `parts`, inserts or
    replaces `rows` by id, and deletes the rows with ids in `deleted`."))

(defn ->text "A part as text, for a host to store." [v] (pr-str v))
(defn <-text "A part from its text." [s] (when s (edn/read-string s)))

;; --- node data: named double arrays ---------------------------------------------------------

(def ^:private blob-magic 0x484C4E31) ; "HLN1"

(defn- put-doubles! [^java.nio.ByteBuffer bb ^doubles a]
  (dotimes [i (alength a)]
    (.putDouble bb (aget a i))))

(defn- get-doubles! [^java.nio.ByteBuffer bb ^long n]
  (let [a (double-array n)]
    (dotimes [i n]
      (aset a i (.getDouble bb)))
    a))

(defn encode-arrays
  "Encode a map of keyword -> ^doubles as bytes: magic, count, then for each
  array in key order a length-prefixed UTF-8 name, a length, and little-endian
  doubles. Doubles, not floats, so a restored node is the node saved, bit for
  bit."
  ^bytes [arrays]
  (let [entries (sort-by (comp str key) arrays)
        with-names (mapv (fn [e]
                           (let [k (key e)
                                 a (val e)]
                             [(.getBytes (str (name k)) "UTF-8") k a]))
                         entries)
        total (reduce (fn [acc e]
                        (let [nm (nth e 0)
                              a (nth e 2)]
                          (+ acc 4 (alength ^bytes nm) 4 (* 8 (alength ^doubles a)))))
                      8 with-names)
        bb (java.nio.ByteBuffer/allocate total)]
    (.order bb java.nio.ByteOrder/LITTLE_ENDIAN)
    (.putInt bb (unchecked-int blob-magic))
    (.putInt bb (count entries))
    (doseq [e with-names]
      (let [nm (nth e 0)
            a (nth e 2)]
        (.putInt bb (alength ^bytes nm))
        (.put bb ^bytes nm)
        (.putInt bb (alength ^doubles a))
        (put-doubles! bb a)))
    (.array bb)))

(defn decode-arrays
  "Decode bytes made by `encode-arrays` into a map of keyword -> double-array.
  Throws when the magic does not match or lengths are truncated/overlarge."
  [^bytes data]
  (when-not (bytes? data)
    (throw (ex-info "holon node blob must be bytes" {:type (some-> data type)})))
  (when (< (alength data) 8)
    (throw (ex-info "truncated holon node blob" {:length (alength data)})))
  (let [bb (java.nio.ByteBuffer/wrap data)]
    (.order bb java.nio.ByteOrder/LITTLE_ENDIAN)
    (when-not (= (.getInt bb) (unchecked-int blob-magic))
      (throw (ex-info "not a holon node blob" {})))
    (let [n (.getInt bb)]
      (when (or (neg? n) (> (long n) (quot (long (.remaining bb)) 12)))
        (throw (ex-info "invalid array count in holon node blob" {:count n :remaining (.remaining bb)})))
      (let [out (loop [i 0 out {}]
                  (if (< i n)
                    (do
                      (when (< (.remaining bb) 4)
                        (throw (ex-info "truncated array header in holon node blob" {:index i})))
                      (let [nlen (.getInt bb)]
                        (when (or (neg? nlen) (> (long nlen) (long (.remaining bb))))
                          (throw (ex-info "invalid array name length in holon node blob"
                                          {:index i :name-length nlen :remaining (.remaining bb)})))
                        (let [nb (byte-array nlen)]
                          (.get bb nb)
                          (when (< (.remaining bb) 4)
                            (throw (ex-info "truncated array length in holon node blob" {:index i})))
                          (let [k (keyword (String. nb "UTF-8"))
                                alen (.getInt bb)]
                            (when (or (neg? alen)
                                      (> (long alen) (quot (long (.remaining bb)) 8)))
                              (throw (ex-info "array length exceeds holon node blob payload"
                                              {:index i :key k :length alen :remaining (.remaining bb)})))
                            (let [a (get-doubles! bb alen)]
                              (recur (inc i) (assoc out k a)))))))
                    out))]
        (when (pos? (.remaining bb))
          (throw (ex-info "trailing bytes in holon node blob" {:remaining (.remaining bb)})))
        out))))

;; --- in-memory store ------------------------------------------------------------------------

(defn- apply-write [state parts rows deleted]
  (-> state
      (update :parts merge parts)
      (update :rows #(apply dissoc % deleted))
      (update :rows into (map (juxt :id identity) rows))))

(defn memory-store
  "A store in an atom."
  []
  (let [state (atom {:parts {} :rows {}})]
    (reify ModelStore
      (read-part [_ part] (get-in @state [:parts part]))
      (read-nodes [_ ids]
        (let [rs (:rows @state)]
          (if ids (vec (keep rs ids)) (vec (vals rs)))))
      (node-ids [_] (keys (:rows @state)))
      (write! [_ parts rows deleted]
        (swap! state apply-write parts rows deleted)
        nil))))

;; --- file store -----------------------------------------------------------------------------
;; A file is: magic, then length-prefixed blocks: the parts as EDN, then per
;; node its id, level, links and data.

(def ^:private file-magic 0x484C4E46) ; "HLNF"

(defn- put-block! [^java.io.OutputStream o ^bytes bs]
  (let [bb (java.nio.ByteBuffer/allocate 4)]
    (.order bb java.nio.ByteOrder/LITTLE_ENDIAN)
    (.putInt bb (alength bs))
    (.write o (.array bb))
    (.write o bs)))

(defn- utf8 ^bytes [^String s] (.getBytes s "UTF-8"))

(defn- read-file-store [path]
  (let [f (io/file path)]
    (if-not (.exists f)
      {:parts {} :rows {}}
      (let [bs (java.nio.file.Files/readAllBytes (.toPath f))
            bb (java.nio.ByteBuffer/wrap bs)
            _ (.order bb java.nio.ByteOrder/LITTLE_ENDIAN)
            block (fn [] (let [b (byte-array (.getInt bb))] (.get bb b) b))
            text (fn [] (String. ^bytes (block) "UTF-8"))]
        (when-not (= (.getInt bb) (unchecked-int file-magic))
          (throw (ex-info "not a holon model file" {:path path})))
        (let [parts (edn/read-string (text))]
          (loop [rows {}]
            (if (pos? (.remaining bb))
              (let [id (text)
                    level (parse-long (text))
                    links (text)
                    data (block)]
                (recur (assoc rows id {:id id :level level :links links :data data})))
              {:parts parts :rows rows})))))))

(defn- write-file-store! [path {:keys [parts rows]}]
  (io/make-parents path)
  (let [tmp (str path ".part")]
    (with-open [o (io/output-stream tmp)]
      (let [bb (java.nio.ByteBuffer/allocate 4)]
        (.order bb java.nio.ByteOrder/LITTLE_ENDIAN)
        (.putInt bb (unchecked-int file-magic))
        (.write o (.array bb)))
      (put-block! o (utf8 (pr-str parts)))
      (doseq [{:keys [id level links data]} (sort-by :id (vals rows))]
        (put-block! o (utf8 id))
        (put-block! o (utf8 (str level)))
        (put-block! o (utf8 (or links "{}")))
        (put-block! o (or data (byte-array 0)))))
    (let [ok (.renameTo (io/file tmp) (io/file path))]
      (when-not ok
        (throw (ex-info "could not rename holon model file into place"
                        {:from tmp :to path}))))))

(defn file-store
  "A store in one binary file at `path`, read whole and written whole: for
  shipping and backing up a model, not for a live one."
  [path]
  (reify ModelStore
    (read-part [_ part] (get-in (read-file-store path) [:parts part]))
    (read-nodes [_ ids]
      (let [rs (:rows (read-file-store path))]
        (if ids (vec (keep rs ids)) (vec (vals rs)))))
    (node-ids [_] (keys (:rows (read-file-store path))))
    (write! [_ parts rows deleted]
      (write-file-store! path (apply-write (read-file-store path) parts rows deleted))
      nil)))

(defn write-file
  "Write parts and rows to a new file at `path`."
  [path parts rows]
  (io/delete-file path true)
  (write! (file-store path) parts rows [])
  nil)

(defn read-file
  "The rows saved at `path`, and its parts when `parts` (a collection of keys) is given."
  ([path] (read-file path nil))
  ([path parts]
   (let [s (file-store path)]
     {:parts (when parts
               (into {} (keep (fn [p] (when-some [v (read-part s p)] [p v])) parts)))
      :rows (read-nodes s nil)})))
