import { useEffect, useState } from "react";
import { RunsPage } from "./pages/RunsPage";
import { RunPage } from "./pages/RunPage";
import { ComparePage } from "./pages/ComparePage";
import { ItemPage } from "./pages/ItemPage";
import { UploadPage } from "./pages/UploadPage";

/** Hash routes: #/runs, #/runs/<id>, #/runs/<id>/items/<item>, #/compare?a=&b=, #/upload */
function useRoute(): { parts: string[]; query: URLSearchParams } {
  const read = () => {
    const [path, qs = ""] = window.location.hash.replace(/^#\/?/, "").split("?");
    return { parts: path.split("/").filter(Boolean).map(decodeURIComponent),
             query: new URLSearchParams(qs) };
  };
  const [route, setRoute] = useState(read);
  useEffect(() => {
    const on = () => setRoute(read());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return route;
}

export function App() {
  const { parts, query } = useRoute();
  const [section] = parts;
  let page;
  if (section === "upload") page = <UploadPage />;
  else if (section === "compare") page = <ComparePage a={query.get("a")} b={query.get("b")} />;
  else if (section === "runs" && parts[2] === "items" && parts[3])
    page = <ItemPage runId={parts[1]} itemId={parts[3]} />;
  else if (section === "runs" && parts[1]) page = <RunPage runId={parts[1]} />;
  else page = <RunsPage />;

  return (
    <>
      <header className="topbar">
        <a href="#/runs" className="brand">ChordScribe</a>
        <nav>
          <a href="#/runs" className={section !== "upload" ? "active" : ""}>Eval runs</a>
          <a href="#/upload" className={section === "upload" ? "active" : ""}>Transcribe</a>
        </nav>
      </header>
      <main>{page}</main>
    </>
  );
}
