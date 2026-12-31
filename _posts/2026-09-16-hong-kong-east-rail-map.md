---
layout: post
title: 九廣到東鐵，香港鐵路歷史地圖
date: 2026-09-16 00:00:00 +0800
description: 從1910年九廣鐵路英段到今日東鐵，沿互動時間軸看列車演變、直通車沿革、沙頭角與和合石支線及香港機場變遷。
tags: hong-kong maps railway
categories: Maps
related_posts: false
_styles: |
  .east-rail-embed { width: 100%; height: 1900px; border: 1px solid #d4e1e7; border-radius: 12px; }
  @media (max-width: 760px) { .east-rail-embed { height: 2600px; } }
---

沿時間軸從1910年的九廣鐵路英段走到今日東鐵。地圖上的列車會沿所選年代的主線行駛，車身示意亦會跟著年代改變，從蒸汽、柴油、電動通勤列車，到SP1900「千九」與現役R-Train九卡列車。點選車站，可閱讀站史與站名照片。

拖曳或雙指縮放地圖。「全港與機場」顯示香港島、九龍、新界、大嶼山與機場，「鐵路沿線」則放大車站。可用「播放列車動畫」按鈕暫停或重新播放；動畫是路線示意，車身並非按比例繪製。已開啟減少動態效果的裝置會先停住列車，仍可自行播放。

<iframe
  src="{{ '/assets/html/east-rail-map.html' | relative_url }}"
  title="1910年至今香港鐵路歷史互動地圖，包含沙頭角及和合石支線"
  width="100%"
  height="1900"
  class="east-rail-embed"
  loading="lazy"
></iframe>

[全頁開啟互動地圖]({{ '/assets/html/east-rail-map.html' | relative_url }})

## 從九龍到廣州的直通車

九廣鐵路最初先有香港英段。1910年10月1日，列車由尖沙咀開往羅湖；中國段於1911年10月5日通車後，香港與廣州之間開始有直通列車。早期旅程會在深圳（當時稱深圳站）更換機車，兩段鐵路由此接成跨境通道。[九廣鐵路百年檔案展](https://www.grs.gov.hk/ws/online/KCR/en/sec1/subsec-3.html)及[九鐵歷史資料冊](https://www.kcrc.com/download/common/about-kcrc/history/KCRC018_Booklet.pdf)記錄了這段發展。

跨境客運在1949年中止，直到1979年4月4日才恢復廣州—九龍直通列車。後來服務延伸至更多內地城市。疫情期間，紅磡出發的城際直通車暫停；2024年7月31日，相關跨境普速列車鐵路口岸正式關閉。這是舊式城際直通車服務的終點，並不代表香港與內地鐵路中斷。廣深港高速鐵路由西九龍站出發，仍提供跨境服務，且不受該次口岸關閉影響。[九廣鐵路百年檔案展](https://www.grs.gov.hk/ws/online/KCR/en/sec2/index.html)、[香港政府憲報公告](https://www.gov.cn/zhengce/zhengceku/202407/P020240731672903346244.pdf)、[港鐵高速鐵路服務資料](https://www.mtr.com.hk/archive/corporate/en/press_release/PR-23-003-E.pdf)。

直通車與東鐵的故事相連，列車用途卻不同。東鐵主要承擔本地通勤，曾與城際直通車共用紅磡至羅湖一帶的路軌。圖上的車輛只代表各年代可辨認的本地主線車型，並非每一班車、每一款列車的復原。東鐵於1982年先開通九龍至沙田的電氣化服務，至1983年才完成全線電氣化。動畫把過渡期標成「分段電氣化」，以免令人以為全線同日換成電動列車。SP1900於2001年投入東鐵服務，2021年退出東鐵並改配屯馬綫。「千九公主」是車迷暱稱，動畫以「SP1900 · 千九」標示。現役R-Train於2021年投入服務。[九鐵歷史](https://www.kcrc.com.hk/en/about-kcrc/history.html)與[港鐵2021年年報](https://www.mtr.com.hk/archive/corporate/ch/investor/annualresult2021/2021AR_eng.pdf)記錄了電氣化進程及東鐵新列車投入服務。

## 如何閱讀歷史地圖

路線、車站和地標按選定年代切換。海岸以現代概略輪廓作定位基準，並非各年代填海邊界的重建。九廣標誌用作時期識別，不表示1910年已使用該款標誌。照片各自標示拍攝日期；機場以1998年7月6日為啟德與赤鱲角的交接點。史料、照片授權及字體說明均收錄於地圖內。

<script>
window.addEventListener('message', function (event) {
  const frame = document.querySelector('.east-rail-embed');
  if (frame && event.source === frame.contentWindow && event.origin === location.origin && event.data?.type === 'rail-history-height' && Number.isFinite(event.data.height)) {
    frame.style.height = Math.max(800, Math.min(10000, event.data.height + 4)) + 'px';
  }
});
</script>
