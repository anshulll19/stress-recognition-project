import { WESAD } from "../content/cohortInfo";
import styles from "./OtherCohort.module.css";

function Rows({ rows }) {
  return (
    <dl className={styles.rows}>
      {rows.map(([key, value]) => (
        <div key={key} className={styles.row}>
          <dt className={styles.key}>{key}</dt>
          <dd className={styles.value}>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

export default function OtherCohort({ dataset }) {
  if (dataset === "wesad") {
    return (
      <div className={styles.stack}>
        <p className={styles.warn}>
          WESAD replay is not available in this dashboard build. This dashboard replays stored
          results and does not run models, and the WESAD window file (data/wesad/wesad_binary.npz)
          is not in this repository, so there are no per-window predictions or waveforms to show.
          UBFC-Phys replay and the decision policy are unaffected.
        </p>
        <section className={styles.card}>
          <h2 className={styles.title}>Deployment checkpoint (from manifest.json)</h2>
          <Rows rows={WESAD.rows} />
          <p className={styles.note}>{WESAD.note}</p>
        </section>
      </div>
    );
  }

  return null;
}
