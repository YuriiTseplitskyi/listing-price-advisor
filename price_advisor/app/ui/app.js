const $ = (selector) => document.querySelector(selector);

const TOOLS = { generator: $("#generator-form"), advisor: $("#advisor-form") };
const DIRECTIONS = {
  keep: "Keep the price",
  consider_lowering: "Consider lowering the price",
  consider_raising: "Consider raising the price",
};

const money = (value, currency) =>
  value === null || value === undefined
    ? "no data"
    : `${Math.round(value).toLocaleString("uk-UA")} ${currency}`;

function element(tag, text, className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
}

function show({ headline, price = "", facts = [], text = "", reasons = [], note = "", factors = [], rows = [], currency = "UAH" }) {
  $("#headline").textContent = headline;
  $("#price").textContent = price;
  $("#price").hidden = !price;
  $("#facts").replaceChildren(
    ...facts.map(([label, value]) => {
      const pair = document.createElement("div");
      pair.append(element("dt", label), element("dd", value));
      return pair;
    }),
  );
  $("#text").textContent = text;
  $("#reasons").replaceChildren(...reasons.map((reason) => element("li", reason)));
  $("#note").textContent = note;
  $("#note").hidden = !note;

  $("#factors-card").hidden = !factors.length;
  $("#factors").replaceChildren(
    ...factors.map((factor) => {
      const up = factor.shap_value > 0;
      const line = document.createElement("li");
      line.append(
        element("span", `${factor.display_name}: ${shorten(factor.feature_value)}`),
        element("span", up ? "raises" : "lowers", up ? "up" : "down"),
      );
      return line;
    }),
  );

  $("#table-card").hidden = !rows.length;
  $("#rows").replaceChildren(
    ...rows.map((row) => {
      const line = document.createElement("tr");
      const title = element("td", row.title);
      title.append(element("small", row.description || row.listing_id));
      line.append(
        title,
        element("td", row.status.toLowerCase()),
        element("td", money(row.price, currency)),
        element("td", row.similarity.toFixed(2)),
      );
      return line;
    }),
  );
}

function shorten(value) {
  const number = Number(value);
  return value !== "" && Number.isFinite(number) ? String(Math.round(number * 100) / 100) : value;
}

function showPrice(result) {
  const { currency, model_prediction: model, decision_explanation: stop, llm_output: llm } = result;
  const shared = { rows: result.comparables, currency, note: result.warnings.join(" ") };
  if (result.price === null) {
    show({
      ...shared,
      headline: stop.summary_uk,
      text: stop.detailed_explanation_uk,
      reasons: stop.next_steps_uk,
    });
    return;
  }
  const { interval_low: low, interval_high: high, label } = model.confidence;
  show({
    ...shared,
    headline: result.title,
    price: money(result.price, currency),
    facts: [
      ["Expected range", `${money(low, currency)} to ${money(high, currency)}`],
      ["Median of similar", money(result.price_summary.median, currency)],
      ["Model confidence", label],
    ],
    text: llm ? `${llm.summary_uk} ${llm.detailed_explanation_uk}` : "",
    reasons: llm ? llm.feature_reasons.map((item) => item.explanation_uk) : [],
    factors: model.shap_values,
  });
}

function showAdvice({ title, currency, diagnostic, explanation, sold, active }) {
  const state = diagnostic.market_state;
  const suggested = diagnostic.suggested_price;
  show({
    headline: `${DIRECTIONS[diagnostic.direction_hint]}: ${title}`,
    price: money(suggested ?? state.current_price, currency),
    facts: [
      ["Price now", money(state.current_price, currency)],
      ["Median sale", money(state.median_sold_price, currency)],
      ["Days active", String(Math.round(state.listing_age_days))],
      ["Days to sell, median", state.median_time_to_sale_days?.toFixed(1) ?? "no data"],
    ],
    text: explanation.summary,
    reasons: explanation.reasons,
    rows: [...sold, ...active],
    currency,
  });
}

async function request(url, payload) {
  const options = payload && {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  };
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) {
    throw new Error(typeof body.detail === "string" ? body.detail : "The request is not valid.");
  }
  return body;
}

function connect(form, url, payload, render) {
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = form.querySelector(".primary");
    button.disabled = true;
    try {
      render(await request(url, payload()));
    } catch (error) {
      show({ headline: "No result", text: error.message });
    } finally {
      button.disabled = false;
    }
  });
}

function addSamples(target, samples, fill) {
  target.replaceChildren(
    ...samples.map((sample) => {
      const button = element("button", sample.label);
      button.type = "button";
      button.addEventListener("click", () => {
        fill(sample);
        target.closest("form").requestSubmit();
      });
      return button;
    }),
  );
}

for (const button of document.querySelectorAll("[data-tool]")) {
  button.addEventListener("click", () => {
    for (const other of document.querySelectorAll("[data-tool]")) {
      other.setAttribute("aria-pressed", String(other === button));
    }
    for (const [name, form] of Object.entries(TOOLS)) {
      form.hidden = name !== button.dataset.tool;
    }
    show({ headline: "Pick a sample or fill in the form" });
  });
}

connect(
  TOOLS.generator,
  "/api/price-generator",
  () => ({
    title: $("#title").value,
    description: $("#description").value,
    category: $("#category").value,
  }),
  showPrice,
);
connect(
  TOOLS.advisor,
  "/api/pricing-advisor",
  () => ({ listing_id: $("#listing-id").value.trim() }),
  showAdvice,
);

try {
  const info = await request("/api/info");
  $("#info").textContent = `Demo on ${info.listings} ${info.data}, LLM ${info.llm}`;
  $("#category").append(...info.categories.map((name) => new Option(name.replace("_", " "), name)));
  addSamples($("#generator-samples"), info.generator_samples, (sample) => {
    $("#title").value = sample.title;
    $("#description").value = sample.description;
  });
  addSamples($("#advisor-samples"), info.advisor_samples, (sample) => {
    $("#listing-id").value = sample.listing_id;
  });
} catch (error) {
  $("#info").textContent = `The API did not answer: ${error.message}`;
}
