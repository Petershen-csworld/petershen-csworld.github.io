---
layout: post
title: 九廣到東鐵：香港鐵路歷史地圖
date: 2026-09-16 00:00:00 +0800
description: 從1910年九廣鐵路英段到今日東鐵，探索沙頭角、和合石支線、車站字樣與香港機場的變遷。
tags: hong-kong maps railway
categories: Maps
related_posts: false
_styles: |
  .east-rail-embed { width: 100%; height: 1900px; border: 1px solid #d4e1e7; border-radius: 12px; }
  @media (max-width: 760px) { .east-rail-embed { height: 2600px; } }
---

移動時間軸，從1910年的九廣鐵路英段走到今日東鐵，探索沙頭角窄軌支線與和合石墳場支線。點選車站，閱讀簡介與真實站名照片。

拖曳或雙指縮放地圖；「全港與機場」顯示香港島、九龍、新界、大嶼山與機場，「鐵路沿線」則放大車站。

<iframe
  src="{{ '/assets/html/east-rail-map.html' | relative_url }}"
  title="1910年至今香港鐵路歷史互動地圖，包含沙頭角及和合石支線"
  width="100%"
  height="1900"
  class="east-rail-embed"
  loading="lazy"
></iframe>

[全頁開啟互動地圖]({{ '/assets/html/east-rail-map.html' | relative_url }})

歷史路線與地標按年代切換，海岸以現代概略輪廓作定位基準，並非各年代填海邊界的重建。九廣標誌用作時期識別，不表示1910年已使用該款標誌。照片各自標示拍攝日期；機場以1998年7月6日為啟德與赤鱲角的交接點。史料、照片授權及字體說明均收錄於地圖內。

<script>
window.addEventListener('message', function (event) {
  const frame = document.querySelector('.east-rail-embed');
  if (frame && event.source === frame.contentWindow && event.origin === location.origin && event.data?.type === 'rail-history-height' && Number.isFinite(event.data.height)) {
    frame.style.height = Math.max(800, Math.min(10000, event.data.height + 4)) + 'px';
  }
});
</script>
