// DEV ONLY. Loaded by app.js on localhost / 127.0.0.1 / file:// when the URL has ?data=...
// Never loaded in production. Swaps state.diagnostics at the data boundary, then calls renderCards().
//   ?data=demo | worst | empty | one | many
(function () {
  const STATES = [
    ['demo', 'Demo'],
    ['worst', 'Worst case'],
    ['empty', 'Empty'],
    ['one', 'One'],
    ['many', '1,000']
  ];

  const base = Date.now();
  let seq = 0;
  const make = (o) => Object.assign({
    id: `fx-${++seq}`,
    timestamp: new Date(base - seq * 60000).toISOString(),
    filename: 'leaf.jpg',
    previewSrc: 'test_images/sample_tomato_healthy.jpg',
    classIndex: 30,
    plantName: 'Tomato',
    botanicalName: 'Solanum lycopersicum',
    agriculturalMetric: 'Vine / Vegetable crop',
    diseaseStatus: 'healthy',
    isHealthy: true,
    confidence: '98.4',
    symptoms: 'No visible symptoms. Leaf colour and texture look normal.',
    recommendation: 'Keep monitoring. Water at the base and avoid wetting foliage.',
    differentials: [{ disease_status: 'Early blight', confidence: '1.1%' }],
    inferenceMode: 'TFLite · MobileNetV3-Large'
  }, o);

  const LONG_SYMPTOMS =
    'Small, dark, water-soaked spots appear first on the older lower leaves, then enlarge into circular lesions with concentric rings and a yellow halo. ' +
    'As the disease progresses the lesions merge, the leaf yellows and dies, and spores spread by rain splash to neighbouring plants. ' +
    'Stem lesions can girdle young seedlings. Fruit may show sunken, leathery spots near the stem end, which often rot in storage. ' +
    'Severe infections cause early defoliation, exposing fruit to sunscald and cutting yield noticeably, especially in warm, humid weather with heavy dew.';

  const LONG_RECO =
    'Remove and destroy infected leaves. Rotate crops for at least two years, mulch to reduce soil splash, space plants for airflow, and water early in the day. ' +
    'If pressure is high, apply a registered fungicide labelled for this crop and follow the interval on the label.';

  const demo = () => [
    make({ filename: 'tomato_healthy.jpg', previewSrc: 'test_images/sample_tomato_healthy.jpg' }),
    make({
      filename: 'corn_rust.jpg', previewSrc: 'test_images/sample_corn_common_rust.jpg', classIndex: 8,
      plantName: 'Corn', botanicalName: 'Zea mays', diseaseStatus: 'Common rust', isHealthy: false, confidence: '91.7',
      symptoms: 'Small, circular to elongate brown pustules on both leaf surfaces.',
      recommendation: 'Plant resistant hybrids; apply a fungicide if pustules appear before tasselling.',
      differentials: [{ disease_status: 'Northern Leaf Blight', confidence: '5.2%' }, { disease_status: 'Gray leaf spot', confidence: '1.9%' }]
    }),
    make({
      filename: 'potato_blight.jpg', previewSrc: 'test_images/sample_potato_early_blight.jpg', classIndex: 20,
      plantName: 'Potato', botanicalName: 'Solanum tuberosum', diseaseStatus: 'Early blight', isHealthy: false, confidence: '72.3',
      symptoms: 'Dark concentric rings on older leaves.', recommendation: 'Remove affected leaves and improve airflow.',
      differentials: [{ disease_status: 'Late blight', confidence: '20.0%' }]
    })
  ];

  const worst = () => [
    // 1. Long realistic camera/phone filename, long disease name, ~600-char text, long differentials
    make({
      filename: 'IMG_20241103_142355_HDR_Backyard_Greenhouse_Row_4_Plant_17_Lower_Canopy_Left_Side_Close_Up_Edited_final_v2.jpg',
      plantName: 'Tomato', botanicalName: 'Solanum lycopersicum',
      diseaseStatus: 'Tomato Yellow Leaf Curl Virus', isHealthy: false, confidence: '63.2',
      symptoms: LONG_SYMPTOMS, recommendation: LONG_RECO,
      differentials: [
        { disease_status: 'Spider mites Two-spotted spider mite', confidence: '18.4%' },
        { disease_status: 'Tomato mosaic virus', confidence: '9.7%' },
        { disease_status: 'Pepper, bell Bacterial spot', confidence: '4.1%' }
      ]
    }),
    // 2. Lowercase "healthy", missing botanical name, confidence exactly 100.0, 1 differential
    make({ filename: 'a.png', botanicalName: '', diseaseStatus: 'healthy', confidence: '100.0', differentials: [] }),
    // 3. Confidence 0.0 and NaN
    make({ filename: 'blurry.jpg', diseaseStatus: 'Septoria leaf spot', isHealthy: false, confidence: '0.0' }),
    make({ filename: 'nan.jpg', diseaseStatus: 'Target Spot', isHealthy: false, confidence: 'NaN', differentials: [{ disease_status: 'Early blight', confidence: 'NaN' }] }),
    // 4. Non-Latin and emoji names a user could realistically supply via a custom metadata file
    make({ filename: 'தக்காளி_இலை_புகைப்படம்_நேற்று_மாலை_வயல்_எண்_3.jpg', plantName: 'தக்காளி', botanicalName: 'Solanum lycopersicum', diseaseStatus: 'ஆரம்ப கருகல் நோய்', isHealthy: false, confidence: '84.0' }),
    make({ filename: 'ورقة_طماطم.jpg', plantName: 'طماطم', botanicalName: '', diseaseStatus: 'لفحة مبكرة', isHealthy: false, confidence: '77.5' }),
    make({ filename: '🍅 my tomato 🌱.jpg', plantName: '🍅 Tomato', diseaseStatus: 'healthy 🌿', confidence: '97.0' }),
    // 5. HTML-special characters must render as text
    make({
      filename: '<b>bold</b> & "quoted" <img src=x onerror=alert(1)>.jpg', plantName: '<i>Tomato</i> & Co',
      botanicalName: 'S. <lycopersicum>', diseaseStatus: 'Rust & <script>alert(1)</script>', isHealthy: false, confidence: '55.5',
      symptoms: '5 < 6 && 7 > 3 — "quoted" \'single\' <b>not bold</b>', recommendation: 'Use &amp; escape once.',
      differentials: [{ disease_status: '<u>Late</u> blight & friends', confidence: '12.0%' }]
    }),
    // 6. Unbroken long token (a path-like filename with no spaces), and a broken thumbnail
    make({
      filename: 'C:/Users/Aleksandra.Wisniewska-Kowalczyk/Pictures/Field_Survey_2024/Block_C/Sector_12/IMG_00000000000000000042.jpeg',
      previewSrc: 'does-not-exist/broken.png', diseaseStatus: 'Cercospora leaf spot Gray leaf spot', plantName: 'Corn (Maize)',
      isHealthy: false, confidence: '49.9'
    }),
    // 7. No symptoms, no recommendation, no differentials, no inference mode
    make({ filename: 'sparse.jpg', symptoms: '', recommendation: '', differentials: [], inferenceMode: '', diseaseStatus: 'Apple scab', isHealthy: false, confidence: '33.3' }),
    // 8. Empty plant and disease strings, bad timestamp
    make({ filename: '', plantName: '', botanicalName: '', diseaseStatus: '', confidence: '', timestamp: 'not-a-date', differentials: [] })
  ];

  const many = () => {
    const out = [];
    const pool = demo().concat(worst());
    for (let i = 0; i < 1000; i++) {
      const src = pool[i % pool.length];
      out.push(Object.assign({}, src, { id: `fx-many-${i}` }));
    }
    return out;
  };

  const build = {
    demo,
    worst,
    empty: () => [],
    one: () => [demo()[0]],
    many
  };

  function current() {
    const v = new URLSearchParams(location.search).get('data');
    return build[v] ? v : 'demo';
  }

  function apply(name) {
    state.diagnostics = build[name]();
    state.openIds.clear();
    renderCards();
  }

  function mountControl() {
    const css = document.createElement('style');
    css.textContent = `
      .fx-bar{position:fixed;left:50%;bottom:calc(12px + env(safe-area-inset-bottom));transform:translateX(-50%);z-index:9999;
        display:flex;gap:2px;padding:2px;border-radius:9px;background:#d4d6d4;font:12px/1 system-ui,sans-serif;
        box-shadow:0 1px 4px rgba(0,0,0,.25);max-width:calc(100vw - 16px)}
      .fx-bar button{all:unset;box-sizing:border-box;padding:7px 10px;border-radius:7px;color:#222;cursor:pointer;white-space:nowrap;min-height:28px}
      .fx-bar button[aria-pressed="true"]{background:#fff;font-weight:600;box-shadow:0 1px 2px rgba(0,0,0,.2)}
      .fx-bar button:focus-visible{outline:2px solid #0a84ff;outline-offset:1px}
      body{padding-bottom:64px}`;
    document.head.appendChild(css);

    const bar = document.createElement('div');
    bar.className = 'fx-bar';
    bar.setAttribute('role', 'group');
    bar.setAttribute('aria-label', 'Dev data fixture');
    STATES.forEach(([key, label]) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = label;
      b.dataset.fx = key;
      b.addEventListener('click', () => {
        const u = new URL(location.href);
        u.searchParams.set('data', key);
        history.replaceState(null, '', u);
        sync();
        apply(key);
      });
      bar.appendChild(b);
    });
    document.body.appendChild(bar);

    function sync() {
      const cur = current();
      bar.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.fx === cur)));
    }
    sync();
  }

  mountControl();
  apply(current());
})();
