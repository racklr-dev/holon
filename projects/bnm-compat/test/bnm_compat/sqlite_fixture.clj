(ns bnm-compat.sqlite-fixture
  "Test ModelStore implementing bnm.store/ModelStore over tables shaped like
  newsroom's world_parts/world_nodes, with read/write instrumentation
  (write counts, rows touched, read-nodes ids)."
  (:require [bnm.store :as bstore]
            [clojure.string :as str]
            [db.jdbc]
            [jdbc.core :as jdbc]))

(def schema
  ["create table if not exists world_parts (
      name text primary key,
      value text not null,
      saved_at integer not null)"
   "create table if not exists world_nodes (
      id text primary key,
      level integer not null,
      links text not null,
      data blob not null)"])

(defn- now-ms [] (System/currentTimeMillis))

(defn open
  "Open a fixture database at `path` (a file or \":memory:\"). Returns
  {:conn :lock :log}."
  [path]
  (let [uri (if (re-find #"^sqlite:" path) path (str "sqlite:" path))
        conn (jdbc/connection uri)]
    (when-not (= ":memory:" path)
      (jdbc/fetch conn ["pragma journal_mode=wal"]))
    (doseq [stmt schema] (jdbc/execute! conn stmt))
    {:conn conn :lock (Object.) :log (atom [])}))

(defn close [{:keys [conn]}] (.close conn))

(defn clear-log! [db] (reset! (:log db) []))
(defn log-entries [db] @(:log db))
(defn writes [db] (filterv #(= :write (:kind %)) (log-entries db)))
(defn read-nodes-calls [db] (filterv #(= :read-nodes (:kind %)) (log-entries db)))

(defn- row->node [r]
  {:id (:id r) :level (long (:level r)) :links (:links r) :data (:data r)})

(defn store
  "A newsroom-shaped bnm.store/ModelStore over `db`."
  [db]
  (let [{:keys [conn lock log]} db]
    (reify bstore/ModelStore
      (read-part [_ part]
        (locking lock
          (swap! log conj {:kind :read-part :part part})
          (some-> (jdbc/fetch-one conn ["select value from world_parts where name = ?"
                                        (name part)])
                  :value bstore/<-text)))
      (read-nodes [_ ids]
        (locking lock
          (swap! log conj {:kind :read-nodes :ids (when ids (vec ids))})
          (if ids
            (into [] (mapcat (fn [chunk]
                               (map row->node
                                    (jdbc/fetch conn (into [(str "select * from world_nodes where id in ("
                                                                  (str/join ", " (repeat (count chunk) "?")) ")")]
                                                         chunk)))))
                  (partition-all 500 ids))
            (mapv row->node (jdbc/fetch conn ["select * from world_nodes"])))))
      (node-ids [_]
        (locking lock
          (mapv :id (jdbc/fetch conn ["select id from world_nodes"]))))
      (write! [_ parts rows deleted]
        (locking lock
          (jdbc/atomic conn
            (doseq [[part v] parts]
              (jdbc/execute! conn ["insert or replace into world_parts (name, value, saved_at) values (?, ?, ?)"
                                   (name part) (bstore/->text v) (now-ms)]))
            (doseq [{:keys [id level links data]} rows]
              (jdbc/execute! conn ["insert or replace into world_nodes (id, level, links, data) values (?, ?, ?, ?)"
                                   id (long level) links data]))
            (doseq [id deleted]
              (jdbc/execute! conn ["delete from world_nodes where id = ?" id])))
          (swap! log conj {:kind :write
                           :parts (vec (sort-by name (keys parts)))
                           :rows (mapv :id rows)
                           :deleted (vec deleted)}))
        nil))))
