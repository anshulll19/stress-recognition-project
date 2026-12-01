import { useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { TABS } from "../content/tabs";
import styles from "./Layout.module.css";

// What the data on screen comes from. Pages change it through the Outlet context.
const SOURCES = {
  replay: "Benchmark replay active",
  recording: "Uploaded recording · physiology API",
};

export default function Layout() {
  const [source, setSource] = useState("replay");

  return (
    <div className={styles.page}>
      <aside className={styles.sidebar}>

        <nav className={styles.nav} aria-label="Dashboard sections">
          {TABS.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              title={label}
              aria-label={label}
              className={({ isActive }) => `${styles.tab} ${isActive ? styles.active : ""}`}
            >
              <Icon size={20} aria-hidden="true" />
            </NavLink>
          ))}
        </nav>
      </aside>

      <div className={styles.content}>
        <header className={styles.header}>
          <div className={styles.brandText}>
            <span className={styles.brandName}>StressSense</span>
            <small className={styles.tagline}>Multimodal &amp; Stress Monitoring</small>
          </div>

        </header>

        <main>
          <Outlet context={{ setSource }} />
        </main>

        <footer className={styles.footer}>
          <p>Research prototype, not a clinical diagnostic system.</p>
        </footer>
      </div>
    </div>
  );
}