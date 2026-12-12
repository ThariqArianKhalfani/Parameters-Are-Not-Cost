// Markdown (dialek naskah) -> Word bergaya jurnal (docx-js): blok judul, abstrak, kata kunci, highlights, bagian bernomor, persamaan bernomor, gambar, tabel garis atas-bawah, rujukan bernomor.
// Pemakaian: node md2paper.js naskah.md keluaran.docx   (jalur gambar relatif terhadap folder Paper/, induk dari docs/)
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, Footer, Header, AlignmentType, BorderStyle, WidthType, ShadingType, PageNumber, VerticalAlign, ImageRun, TabStopType, Tab, LineNumberRestartFormat,
} = require("docx");

// Modo Elsevier (2026-12-09): --els=manuscript | appendix | title | highlights. Sem a opcao, a saida e identica a de antes.
//   manuscript: titulo, resumo e palavras-chave (sem autores), corpo 12 pt com espacamento 1,5 e numeracao continua de linhas, sem cabecalho; appendix: so o corpo (espacamento simples + numeracao de linhas);
//   title: pagina de titulo (autores, afiliacao, autor correspondente, detalhes); highlights: so os destaques. Legendas "Table A.1." e "Fig. A.1." (estilo Elsevier) so neste modo.
const [, , inFile, outFile] = process.argv;
const ELS = ((process.argv.find((a) => a.startsWith("--els=")) || "").split("=")[1]) || "";
const ROOT = path.resolve(path.dirname(inFile), "..");
const md = fs.readFileSync(inFile, "utf8").replace(/\r/g, "").split("\n");
const FONT = "Times New Roman", W = 9072; // lebar isi A4 dengan margin 2,5 cm (DXA)

// ---------- teks sebaris: **tebal**, *miring*, `kode`, [TBD ...], subskrip a_b / a_{bc}
function subRuns(text, base) {
  const out = [];
  const re = /([A-Za-zρΔαΣ])_(\{[^}]+\}|[A-Za-z0-9]+)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ ...base, text: text.slice(last, m.index) }));
    out.push(new TextRun({ ...base, text: m[1] }));
    out.push(new TextRun({ ...base, text: m[2].replace(/^\{|\}$/g, ""), subScript: true }));
    last = m.index + m[0].length;
  }
  if (last < text.length) out.push(new TextRun({ ...base, text: text.slice(last) }));
  return out;
}
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`|\[TBD[^\]]*\])/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(...subRuns(text.slice(last, m.index), base));
    const t = m[0];
    if (t.startsWith("**")) out.push(...subRuns(t.slice(2, -2), { ...base, bold: true }));
    else if (t.startsWith("`")) out.push(new TextRun({ ...base, text: t.slice(1, -1), font: "Consolas", size: Math.max(16, (base.size || 22) - 2) }));
    else if (t.startsWith("[TBD")) out.push(new TextRun({ ...base, text: t, highlight: "yellow" }));
    else out.push(...subRuns(t.slice(1, -1), { ...base, italics: true }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(...subRuns(text.slice(last), base));
  return out;
}

const thick = { style: BorderStyle.SINGLE, size: 12, color: "000000" }, thin = { style: BorderStyle.SINGLE, size: 6, color: "000000" }, none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
function tableBook(rows) {
  const hdr = rows[0], body = rows.slice(2), n = hdr.length;
  const small = n >= 10;                                   // tabel lebar (mis. 13 kolom): huruf 7 pt, margin sel rapat, kolom pertama lebih lebar
  const fsz = small ? 14 : 18, mg = small ? 25 : 70;
  const len = Array.from({ length: n }, (_, i) => Math.max(...[hdr[i], ...body.map((r) => r[i] || "")].map((t) => t.replace(/[*`]/g, "").length)));
  // v2.8: tabel posisi (kolom berisi hanya simbol ✓ ◐ –): kolom simbol sempit dan rata tengah, kolom pertama lebar
  const SYMRE = /^(✓|◐|–)$/;
  const symCol = Array.from({ length: n }, (_, i) => i > 0 && body.length > 0 && body.every((r) => SYMRE.test(bersihSim(r[i]))));
  function bersihSim(t) { return (t || "").replace(/[*`]/g, "").trim(); }
  const wt0 = small ? len.map((l, i) => (i === 0 ? Math.max(l, 6) * 1.05 : Math.max(l, 5))) : len.map((l) => Math.sqrt(Math.min(Math.max(l, 6), 46) + 4));
  const wt = symCol.some(Boolean) ? wt0.map((x, i) => (i === 0 ? 9 : symCol[i] ? 4.6 : x)) : wt0;
  const tot = wt.reduce((a, b) => a + b, 0);
  const ws = wt.map((x) => Math.floor((x / tot) * W));
  const numCol = Array.from({ length: n }, (_, i) => i > 0 && body.filter((r) => /^[\d−+\-(\[]/.test((r[i] || "").replace(/\*/g, ""))).length >= Math.ceil(body.length / 2));
  // README 30.157: pada tabel PERBANDINGAN (ada model pesaing) baris atau kolom PLS-Net diberi latar merah muda dan nama berwarna merah tua; tabel yang hanya berisi varian PLS-Net tidak disorot
  const bersih = (t) => (t || "").replace(/[*`]/g, "").trim();
  const PLSRE = /^(PLS-Net( v\d+)?( \([^)]*\))?|PLS v\d+( \([^)]*\))?|v(1|2002|2006|2028)( accuracy \(%\))?|PLS-Net v\d+ accuracy.*)$/;
  const RIVRE = /ResNet|RepNet|MobileNet|ShuffleNet|GhostNet|ECN|^RN-|^Rep$|^MBv|^Shuf$|^Ghost$/;
  const plsCol = hdr.map((h, i) => i > 0 && PLSRE.test(bersih(h)));
  const sorotKolom = plsCol.some(Boolean) && hdr.some((h, i) => !plsCol[i] && RIVRE.test(bersih(h)));
  const plsRow = body.map((r) => PLSRE.test(bersih(r[0])) || PLSRE.test(bersih(r[1])));
  const sorotBaris = plsRow.some(Boolean) && body.some((r, k) => !plsRow[k] && (RIVRE.test(bersih(r[0])) || RIVRE.test(bersih(r[1]))));
  const studyRow = body.map((r) => /^Present study$/i.test(bersih(r[0])));   // v2.8: baris "Present study" ditebalkan dan diberi latar merah muda
  const cell = (t, i, top, bottom, bold, k) => {
    const diKolom = sorotKolom && plsCol[i], diBaris = k !== undefined && ((sorotBaris && plsRow[k]) || studyRow[k]);
    const nama = (diKolom && k === undefined) || (diBaris && PLSRE.test(bersih(t))) || (k !== undefined && studyRow[k] && i === 0);
    return new TableCell({
    ...((diKolom || diBaris) ? { shading: { fill: "FBE3E7", type: ShadingType.CLEAR, color: "auto" } } : {}),
    width: { size: ws[i], type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER, margins: { top: small ? 25 : 40, bottom: small ? 25 : 40, left: mg, right: mg },
    borders: { top: top || none, bottom: bottom || none, left: none, right: none },
    children: [new Paragraph({ keepNext: symCol.some(Boolean) && !(k !== undefined && k === body.length - 1), alignment: symCol[i] ? AlignmentType.CENTER : numCol[i] ? AlignmentType.RIGHT : AlignmentType.LEFT, spacing: { after: 0, line: 240 }, children: runs(t, { size: fsz, font: FONT, bold: bold || nama, ...(nama ? { color: "9E0B24" } : {}) }) })],
  });
  };
  const trs = [new TableRow({ tableHeader: true, cantSplit: true, children: hdr.map((t, i) => cell(t, i, thick, thin, true)) })];
  body.forEach((r, k) => trs.push(new TableRow({ cantSplit: true, children: Array.from({ length: n }, (_, i) => cell(r[i] || "", i, null, k === body.length - 1 ? thick : null, false, k)) })));
  return new Table({ width: { size: ws.reduce((a, b) => a + b, 0), type: WidthType.DXA }, columnWidths: ws, rows: trs });
}

function pngSize(file) {
  const b = fs.readFileSync(file);
  return [b.readUInt32BE(16), b.readUInt32BE(20)];
}

const kids = [];
const fm = { authors: "", affil: "", corr: "", status: "", abs: "", kw: "", title: "", note: "", high: [] };
let i = 0;
// ---------- front matter
for (; i < md.length && !/^## /.test(md[i]); i++) {
  const l = md[i];
  let m;
  if ((m = l.match(/^TITLE:\s*(.*)$/))) fm.title = m[1];
  else if ((m = l.match(/^AUTHORS:\s*(.*)$/))) fm.authors = m[1];
  else if ((m = l.match(/^AFFIL:\s*(.*)$/))) fm.affil = m[1];
  else if ((m = l.match(/^CORR:\s*(.*)$/))) fm.corr = m[1];
  else if ((m = l.match(/^STATUS:\s*(.*)$/))) fm.status = m[1];
  else if ((m = l.match(/^ABSTRACT:\s*(.*)$/))) fm.abs = m[1];
  else if ((m = l.match(/^KEYWORDS:\s*(.*)$/))) fm.kw = m[1];
  else if ((m = l.match(/^NOTE:\s*(.*)$/))) fm.note = m[1];
  else if (/^HIGHLIGHTS:/.test(l)) { /* butir menyusul */ }
  else if (/^- /.test(l)) fm.high.push(l.slice(2));
}
const C = (t, o = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: o.after ?? 100, line: 264 }, children: runs(t, { font: FONT, size: o.size || 22, bold: o.bold, italics: o.italics, color: o.color }) });
if (!ELS) {
kids.push(C(fm.title, { size: 34, bold: true, after: 200 }));
kids.push(C(fm.authors, { size: 22, after: 60 }));
kids.push(C(fm.affil, { size: 18, italics: true, after: 40 }));
kids.push(C(fm.corr, { size: 18, after: 120 }));
kids.push(new Paragraph({ spacing: { after: 160 }, alignment: AlignmentType.CENTER, border: { top: thin, bottom: thin }, children: runs(fm.status, { font: FONT, size: 17, italics: true, color: "444444" }) }));
kids.push(new Paragraph({ spacing: { before: 60, after: 60 }, children: [new TextRun({ text: "Abstract", font: FONT, size: 22, bold: true })] }));
kids.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 100, line: 252 }, indent: { left: 284, right: 284 }, children: runs(fm.abs, { font: FONT, size: 20 }) }));
kids.push(new Paragraph({ spacing: { after: 100 }, indent: { left: 284, right: 284 }, children: [new TextRun({ text: "Keywords: ", font: FONT, size: 20, bold: true }), ...runs(fm.kw, { font: FONT, size: 20 })] }));
kids.push(new Paragraph({ spacing: { before: 60, after: 40 }, indent: { left: 284 }, children: [new TextRun({ text: "Highlights", font: FONT, size: 20, bold: true })] }));
fm.high.forEach((h) => kids.push(new Paragraph({ spacing: { after: 30, line: 250 }, indent: { left: 640, hanging: 260 }, children: [new TextRun({ text: "•  ", font: FONT, size: 20 }), ...runs(h, { font: FONT, size: 20 })] })));
kids.push(new Paragraph({ spacing: { after: 120 }, border: { bottom: thin }, children: [] }));
} else {
  const E = (t, o = {}) => new Paragraph({ alignment: o.align || AlignmentType.LEFT, keepNext: !!o.keepNext, spacing: { before: o.before || 0, after: o.after ?? 120, line: o.line || 276 }, indent: o.indent, children: runs(t, { font: FONT, size: o.size || 24, bold: o.bold, italics: o.italics }) });
  kids.push(E(fm.title, { size: 30, bold: true, after: 240, line: 300 }));
  if (ELS === "title") {
    kids.push(E(fm.authors, { size: 26, after: 80 }));
    kids.push(E(fm.affil, { size: 22, italics: true, after: 80 }));
    kids.push(E(fm.corr, { size: 22, after: 240 }));
  }
  if (ELS === "appendix" && fm.note) kids.push(E(fm.note, { italics: true, after: 200 }));
  if (ELS === "manuscript") {
    kids.push(E("Abstract", { bold: true, before: 120, after: 80, keepNext: true }));
    kids.push(E(fm.abs, { align: AlignmentType.JUSTIFIED, line: 360, after: 160 }));
    kids.push(E("**Keywords:** " + fm.kw, { line: 360, after: 240 }));
  }
  if (ELS === "highlights") {
    kids.push(E("Highlights", { bold: true, size: 26, after: 160 }));
    fm.high.forEach((h) => kids.push(new Paragraph({ spacing: { after: 100, line: 300 }, indent: { left: 540, hanging: 360 }, children: [new TextRun({ text: "•  ", font: FONT, size: 24 }), ...runs(h, { font: FONT, size: 24 })] })));
    i = md.length;   // so os destaques: o corpo nao entra
  }
}

// ---------- badan
let para = [], figN = 0, tabCap = null;
const BS = ELS ? 24 : 22, BL = ELS === "manuscript" ? 360 : 276;          // corpo: 12 pt e espacamento 1,5 no manuscrito Elsevier; 11 pt e 1,15 nos demais
const flush = () => { if (para.length) { kids.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: ELS ? 120 : 110, line: BL }, children: runs(para.join(" "), { font: FONT, size: BS }) })); para = []; } };
const capPara = (label, rest, keepNext) => new Paragraph({ alignment: AlignmentType.JUSTIFIED, keepNext, spacing: { before: keepNext ? 120 : 40, after: keepNext ? 60 : 180, line: 250 }, children: [new TextRun({ text: label + " ", font: FONT, size: 19, bold: true }), ...runs(rest, { font: FONT, size: 19 })] });
for (; i < md.length; i++) {
  const l = md[i];
  let m;
  if (/^\|/.test(l)) {
    flush();
    const rows = [];
    while (i < md.length && /^\|/.test(md[i])) { rows.push(md[i].trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim())); i++; }
    i--;
    kids.push(tableBook(rows));
    kids.push(new Paragraph({ spacing: { after: 140 }, children: [] }));
  } else if ((m = l.match(ELS ? /^(Table (?:A\.)?\d+\.)\s*(.*)$/ : /^(Table \d+\.)\s*(.*)$/))) { flush(); kids.push(capPara(m[1], m[2], true)); }
  else if ((m = l.match(/^!\[(.*)\]\((.*?)\)(\{w=([\d.]+)\})?\s*$/))) {
    flush();
    figN++;
    const f = path.join(ROOT, m[2]);
    const [pw, ph] = pngSize(f);
    const wIn = Math.min(parseFloat(m[4] || "6.0"), 6.3), wPx = Math.round(wIn * 96), hPx = Math.round(wPx * ph / pw);
    kids.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 40 }, children: [new ImageRun({ type: "png", data: fs.readFileSync(f), transformation: { width: wPx, height: hPx }, altText: { title: `Fig. ${figN}`, description: m[1].slice(0, 160), name: path.basename(f) } })] }));
    const cm = m[1].match(ELS ? /^(Fig\. (?:A\.)?\d+\.)\s*(.*)$/ : /^(Fig\. \d+\.)\s*(.*)$/);
    kids.push(capPara(cm ? cm[1] : `Fig. ${figN}.`, cm ? cm[2] : m[1], false));
  } else if ((m = l.match(/^\$\$\s*(.*?)\s*\$\$\s*\((\d+)\)\s*$/))) {
    flush();
    kids.push(new Paragraph({ tabStops: [{ type: TabStopType.CENTER, position: Math.floor(W / 2) }, { type: TabStopType.RIGHT, position: W }], spacing: { before: 80, after: 120 },
      children: [new TextRun({ children: [new Tab()] }), ...subRuns(m[1], { font: "Cambria Math", size: 22 }), new TextRun({ children: [new Tab()], font: FONT }), new TextRun({ text: `(${m[2]})`, font: FONT, size: 22 })] }));
  } else if (/^## /.test(l)) { flush(); kids.push(new Paragraph({ keepNext: true, spacing: { before: 280, after: 110 }, children: runs(l.slice(3), { font: FONT, size: 24, bold: true }) })); }
  else if (/^### /.test(l)) { flush(); kids.push(new Paragraph({ keepNext: true, spacing: { before: 180, after: 90 }, children: runs(l.slice(4), { font: FONT, size: BS, bold: true, italics: true }) })); }
  else if (/^\[\d+\] /.test(l)) { flush(); kids.push(new Paragraph({ alignment: AlignmentType.LEFT, spacing: { after: ELS ? 80 : 50, line: ELS ? 264 : 244 }, indent: { left: 540, hanging: 540 }, children: runs(l, { font: FONT, size: ELS ? 21 : 19 }) })); }
  else if (/^\d+\. /.test(l)) { flush(); kids.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 70, line: ELS ? BL : 270 }, indent: { left: 400, hanging: 400 }, children: runs(l, { font: FONT, size: BS }) })); }
  else if (l.trim() === "\\pagebreak") { flush(); kids.push(new Paragraph({ pageBreakBefore: true, spacing: { after: 0 }, children: [] })); }
  else if (/^\s*$/.test(l)) flush();
  else para.push(l.trim());
}
flush();

const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: 22 } } } },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1417, right: 1417, bottom: 1417, left: 1417 } }, ...((ELS === "manuscript" || ELS === "appendix") ? { lineNumbers: { countBy: 1, restart: LineNumberRestartFormat.CONTINUOUS, distance: 400 } } : {}) },
    ...(ELS ? {} : { headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: "Parameters Are Not Cost · preprint draft " + ((fm.status.match(/draft (v[\d.]+)/) || [])[1] || ""), font: FONT, size: 16, italics: true, color: "666666" })] })] }) } }),
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: ELS ? [PageNumber.CURRENT] : [PageNumber.CURRENT, " / ", PageNumber.TOTAL_PAGES], font: FONT, size: 18, color: "444444" })] })] }) },
    children: kids,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(outFile, b); console.log("ditulis", outFile, b.length, "byte", figN, "gambar"); });
