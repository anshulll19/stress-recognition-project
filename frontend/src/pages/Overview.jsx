import { OVERVIEW as O } from "../content/overview";
import styles from "./Overview.module.css";
import TrajectoryChart from "../components/TrajectoryChart";

function Rich({ parts }) {
  return parts.map((p, i) =>
    p.b ? <strong key={i}>{p.t}</strong> : <span key={i}>{p.t}</span>,
  );
}

function CardHead({ title, subtitle, badge }) {
  return (
    <div className={styles.cardHead}>
      <div>
        <h2 className={styles.cardTitle}>{title}</h2>
        <p className={styles.cardSub}>{subtitle}</p>
      </div>
      {badge && (
        <span className={styles.pill} data-tone="info">
          {badge}
        </span>
      )}
    </div>
  );
}

export default function Overview() {

  return (
    <div className={styles.overview}>
      <div className={styles.layout}>
        <div className={styles.main}>
          <section className={styles.hero}>
            <div>
              <h1 className={styles.heroTitle}>Overview</h1>
              <p className={styles.heroSub}>{O.subtitle}</p>
            </div>
            <div className={styles.statRow}>
              {O.highlights.map((h, i) => (
                <div key={h.label} className={styles.stat} data-variant={i}>
                  <span className={styles.statValue}>{h.value}</span>
                  <span className={styles.statLabel}>{h.label}</span>
                </div>
              ))}
            </div>
          </section>

          <section className={styles.engines}>
            {O.engines.map((e) => (
              <div key={e.label} className={styles.flip} tabIndex={0}>
                <div className={styles.flipInner}>
                  <div className={`${styles.card} ${styles.face}`}>
                    <p className={styles.engineLabel}>{e.label}</p>
                    <p className={styles.engineValue}>{e.value}</p>
                  </div>
                  <div className={`${styles.card} ${styles.face} ${styles.back}`}>
                    <p className={styles.engineLabel}>{e.label}</p>
                    <p className={styles.engineNote}>{e.note}</p>
                  </div>
                </div>
              </div>
            ))}
          </section>
        </div>

        <aside className={styles.side}>
          <section className={styles.panel}>
            <div className={styles.panelHead}>
              <div>
                <h2 className={styles.panelTitle}>{O.trajectory.title}</h2>
                <p className={styles.panelSub}>{O.trajectory.subtitle}</p>
              </div>
              <span className={styles.pill} data-tone="glass">
                {O.trajectory.badge}
              </span>
            </div>
            <TrajectoryChart />
          </section>

<section className={styles.card}>
            <h2 className={styles.cardTitle} style={{ marginBottom: "1rem" }}>
              Model Registry
            </h2>
            <dl className={styles.rows}>
              {O.registry.map((m) => (
                <div key={m.name} className={styles.row}>
                  <dt>{m.name}</dt>
                  <dd style={{ margin: 0 }}>
                    <span className={styles.pill} data-tone={m.tone}>
                      {m.status}
                    </span>
                  </dd>
                </div>
              ))}
            </dl>
          </section>

        </aside>
      </div>

    </div>
  );
}
