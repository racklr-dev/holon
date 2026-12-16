(ns holon.store.sqlite
  "A live ModelStore over SQLite (system libsqlite3 through jolt-lang/db).

  The mapping follows newsroom's world-model-store for bayesian-news-model:
  two tables, model_parts (name, value as EDN text, saved_at) and model_nodes
  (id, level, links as EDN text, data as a blob). One connection, writes
  serialised by a lock, each write one transaction."
  (:require [db.jdbc]
            [holon.store :as store]
            [jdbc.core :as jdbc]
            [clojure.string :as str]))

(def schema
  ["create table if not exists model_parts (
      name text primary key,
      value text not null,
      saved_at integer not null)"
   "create table if not exists model_nodes (
      id text primary key,
      level integer not null,
      links text not null,
      data blob not null)"])

(defn- now-ms [] (System/currentTimeMillis))

(defn open
  "Open a sqlite store at `path` (a file, or \":memory:\")."
  [path]
  (let [uri (if (re-find #"^sqlite:" path) path (str "sqlite:" path))
        conn (jdbc/connection uri)]
    (when-not (= ":memory:" path)
      (jdbc/fetch conn ["pragma journal_mode=wal"]))
    (doseq [stmt schema] (jdbc/execute! conn stmt))
    {:conn conn :lock (Object.)}))

(defn close [{:keys [conn]}] (.close conn))

(defn- row->node [r]
  {:id (:id r) :level (long (:level r)) :links (:links r) :data (:data r)})

(defn sqlite-store
  "A ModelStore over an open store map from `open`."
  [{:keys [conn lock]}]
  (reify store/ModelStore
    (read-part [_ part]
      (locking lock
        (some-> (jdbc/fetch-one conn ["select value from model_parts where name = ?" (name part)])
                :value store/<-text)))
    (read-nodes [_ ids]
      (locking lock
        (if ids
          (into [] (mapcat (fn [chunk]
                             (map row->node
                                  (jdbc/fetch conn (into [(str "select * from model_nodes where id in ("
                                                                (str/join ", " (repeat (count chunk) "?")) ")")]
                                                         chunk)))))
                (partition-all 500 ids))
          (mapv row->node (jdbc/fetch conn ["select * from model_nodes"])))))
    (node-ids [_]
      (locking lock
        (mapv :id (jdbc/fetch conn ["select id from model_nodes"]))))
    (write! [_ parts rows deleted]
      (locking lock
        (jdbc/atomic conn
          (doseq [[part v] parts]
            (jdbc/execute! conn ["insert or replace into model_parts (name, value, saved_at) values (?, ?, ?)"
                                 (name part) (store/->text v) (now-ms)]))
          (doseq [{:keys [id level links data]} rows]
            (jdbc/execute! conn ["insert or replace into model_nodes (id, level, links, data) values (?, ?, ?, ?)"
                                 id (long (or level 0)) (or links "{}") data]))
          (doseq [id deleted]
            (jdbc/execute! conn ["delete from model_nodes where id = ?" id]))))
      nil)))
